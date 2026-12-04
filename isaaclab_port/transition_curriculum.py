"""Flat-ground low-level training with steady gaits and random hot changes."""
import math

import torch


class TransitionCurriculum:
    def __init__(self, commands, dt, stable_fraction=.25, dwell=(2.,4.)):
        if not 0<=stable_fraction<=1 or not 1.2<dwell[0]<=dwell[1]:
            raise ValueError("Require a valid steady-episode fraction and dwell interval")
        self.dt,self.stable_fraction,self.dwell=dt,stable_fraction,dwell
        n=len(commands);self.gait=torch.zeros(n,device=commands.device,dtype=torch.long)
        self.first=torch.ones(n,device=commands.device,dtype=torch.bool)
        self.stable=self.first.clone()
        self.first_target=self.gait.clone()
        self.next_switch=self.gait.clone()
        self.next_velocity=self.gait.clone()
        self.velocity_start=commands[:,:3].clone()
        self.velocity_target=self.velocity_start.clone()
        self.velocity_progress=commands.new_ones(n)
        self.velocity_duration=commands.new_full((n,),dt)
        self.pair_counts=torch.zeros(6,6,device=commands.device,dtype=torch.long)
        self.reset_counts=torch.zeros(2,device=commands.device,dtype=torch.long)

    def _interval(self, values, low, high):
        return ((low+(high-low)*torch.rand_like(values,dtype=torch.float32))/self.dt).ceil().long()

    def reset(self, ids, commands):
        self.gait[ids]=0
        self.first[ids]=True
        self.stable[ids]=torch.rand_like(self.gait[ids],dtype=torch.float32)<self.stable_fraction
        self.first_target[ids]=torch.randint(6,self.gait[ids].shape,device=self.gait.device)
        # Preserve the entire validated Trot boot before the first gait request.
        self.next_switch[ids]=self._interval(self.gait[ids],2.6,3.6)
        self.next_velocity[ids]=self._interval(self.gait[ids],3.,5.)
        self.velocity_start[ids]=self.velocity_target[ids]=commands[:,:3]
        self.velocity_progress[ids]=1.
        self.velocity_duration[ids]=self.dt
        flags=self.stable[ids].long()
        self.reset_counts.add_(torch.bincount(flags,minlength=2))

    def step(self, steps, ready, commands):
        velocity_due=steps>=self.next_velocity
        count=int(velocity_due.sum())
        self.velocity_start[velocity_due]=commands[velocity_due,:3]
        draw=torch.rand(count,3,device=commands.device)
        self.velocity_target[velocity_due]=draw*commands.new_tensor([.7,.2,.4])+commands.new_tensor([.5,-.1,-.2])
        self.velocity_duration[velocity_due]=torch.rand(count,device=commands.device).mul(.5).clamp_min(self.dt)
        self.velocity_progress[velocity_due]=0.
        self.next_velocity[velocity_due]=steps[velocity_due]+self._interval(steps[velocity_due],3.,5.)
        self.velocity_progress.add_(self.dt/self.velocity_duration).clamp_(max=1.)
        commands[:,:3]=torch.lerp(self.velocity_start,self.velocity_target,self.velocity_progress[:,None])
        due=(steps>=self.next_switch)&ready
        candidate=(self.gait+torch.randint(1,6,self.gait.shape,device=commands.device))%6
        candidate=torch.where(self.first,self.first_target,candidate)
        changed=due&(candidate!=self.gait)
        pairs=self.gait[changed]*6+candidate[changed]
        self.pair_counts.add_(torch.bincount(pairs,minlength=36).reshape(6,6))
        self.gait[changed]=candidate[changed]
        self.first[due]=False
        self.next_switch[due]=steps[due]+self._interval(steps[due],*self.dwell)
        self.next_switch[due&self.stable]=2**30
        return changed,self.gait

    def statistics(self):
        matrix=self.pair_counts.cpu().tolist()
        return dict(pair_counts=matrix,ordered_pairs_observed=int((self.pair_counts>0).sum()),
            total_switches=int(self.pair_counts.sum()),
            sampled_switching_episodes=int(self.reset_counts[0]),sampled_steady_episodes=int(self.reset_counts[1]),
            stable_fraction=self.stable_fraction,dwell_seconds=list(self.dwell),
            first_request_seconds=[2.6,3.6],velocity_change_interval_seconds=[3.,5.],
            velocity_ramp_seconds=[self.dt,.5])


class StandCurriculum(TransitionCurriculum):
    """Interleave the six moving gaits with actor-controlled stops and starts."""

    def __init__(self, commands, dt, stable_fraction, dwell, stand):
        super().__init__(commands, dt, stable_fraction, dwell)
        self.stand = stand
        self.stop_episode = torch.zeros_like(self.stable)
        self.stop_step = self.gait.clone()
        self.restart_step = self.gait.clone()
        self.second_stop_step = self.gait.clone()
        self.stand_events = self.reset_counts.clone()
        self.cold_starts = self.reset_counts.new_zeros(())
        self.stand_samples = self.reset_counts.new_zeros(())

    def reset(self, ids, commands):
        super().reset(ids, commands)
        draw = torch.rand_like(self.gait[ids], dtype=torch.float32)
        stop_episode = draw < .45
        cold_stand = draw < .15
        self.stop_episode[ids] = stop_episode
        self.stop_step[ids] = torch.where(cold_stand, 0, self._interval(self.gait[ids], 2.8, 4.2))
        self.restart_step[ids] = self.stop_step[ids] + self._interval(self.gait[ids], 2.6, 3.5)
        self.second_stop_step[ids] = self.restart_step[ids] + self._interval(self.gait[ids], 3.0, 4.5)
        self.next_switch[ids] = torch.where(stop_episode, 2**30, self.next_switch[ids])
        self.next_velocity[ids] = torch.where(stop_episode, 2**30, self.next_velocity[ids])
        self.stand.reset_selected(ids, commands)
        self.stand.start_standing(ids[cold_stand])
        self.cold_starts.add_(cold_stand.sum())

    def step(self, steps, ready, commands):
        changed, gait = super().step(steps, ready, commands)
        stop = self.stop_episode & (((steps >= self.stop_step) & (steps < self.restart_step))
                                    | (steps >= self.second_stop_step))
        changed_stand = self.stand.request(stop, ready)
        self.stand_events[0].add_((changed_stand & stop).sum())
        self.stand_events[1].add_((changed_stand & ~stop).sum())
        self.stand.advance(commands[:, :3], self.dt)
        self.stand_samples.add_((self.stand.weight >= 1.).sum())
        return changed, gait

    def statistics(self):
        return {**super().statistics(), 'commanded_stops': int(self.stand_events[0]),
                'commanded_restarts': int(self.stand_events[1]), 'cold_stand_resets': int(self.cold_starts),
                'full_stand_environment_steps': int(self.stand_samples)}
