"""Flat-ground low-level training with steady gaits and random hot changes."""
import torch

from gait_profiles import TROT_RUN_THRESHOLD

FOCUS_SCENARIOS = ('original', 'speed_only', 'switch_only', 'speed_and_switch', 'steady_run', 'near_stop_run')


def flat_velocity_commands(values, max_vx, min_vx=.5):
    forward = values[:, 0] if min_vx != .5 or max_vx <= 1.2 else values[:, 0].square()
    return torch.stack((min_vx + (max_vx - min_vx) * forward,
                        .2 * (values[:, 1] - .5), .4 * (values[:, 2] - .5)), dim=-1)


class TransitionCurriculum:
    def __init__(self, commands, dt, stable_fraction=.25, dwell=(2.,4.), max_vx=1.2, min_vx=.5,
                 focus_fraction=0., focus_profile='balanced'):
        if not 0<=stable_fraction<=1 or not 1.2<dwell[0]<=dwell[1]:
            raise ValueError("Require a valid steady-episode fraction and dwell interval")
        self.dt,self.stable_fraction,self.dwell=dt,stable_fraction,dwell
        self.max_vx, self.min_vx = max_vx, min_vx
        n=len(commands);self.gait=torch.zeros(n,device=commands.device,dtype=torch.long)
        self.first=torch.ones(n,device=commands.device,dtype=torch.bool)
        self.stable=self.first.clone()
        self.no_switch = torch.zeros_like(self.stable)
        self.first_target=self.gait.clone()
        self.next_switch=self.gait.clone()
        self.next_velocity=self.gait.clone()
        self.velocity_start=commands[:,:3].clone()
        self.velocity_target=self.velocity_start.clone()
        self.velocity_progress=commands.new_ones(n)
        self.velocity_duration=commands.new_full((n,),dt)
        self.pair_counts=torch.zeros(6,6,device=commands.device,dtype=torch.long)
        self.reset_counts=torch.zeros(2,device=commands.device,dtype=torch.long)
        self.focus_fraction = focus_fraction
        self.focus_profile = focus_profile
        self.focus_scenarios = FOCUS_SCENARIOS if focus_profile == 'endpoint' else FOCUS_SCENARIOS[:4]
        self.focus = torch.zeros_like(self.gait)
        if focus_fraction:
            self.focus_low = commands.new_zeros(n)
            self.focus_high = commands.new_zeros(n)
            self.focus_gap = torch.zeros_like(self.gait)
            self.focus_speed_events = torch.zeros_like(self.gait)
            self.focus_gait_events = torch.zeros_like(self.gait)
            self.focus_counts = torch.zeros(len(self.focus_scenarios), device=commands.device, dtype=torch.long)
            self.focus_velocity_counts = torch.zeros_like(self.focus_counts)
            self.focus_switch_counts = torch.zeros_like(self.focus_counts)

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
        if self.focus_fraction:
            self._reset_focus(ids, commands)
        self.velocity_start[ids]=self.velocity_target[ids]=commands[:,:3]
        self.velocity_progress[ids]=1.
        self.velocity_duration[ids]=self.dt
        flags=self.stable[ids].long()
        self.reset_counts.add_(torch.bincount(flags,minlength=2))

    def _reset_focus(self, ids, commands):
        draw = torch.rand_like(self.gait[ids], dtype=torch.float32)
        focus = (draw * ((len(self.focus_scenarios) - 1) / self.focus_fraction)).long() + 1
        focus = torch.where(draw < self.focus_fraction, focus, 0)
        focused = focus > 0
        self.focus[ids] = focus
        self.focus_counts.add_(torch.bincount(focus, minlength=len(self.focus_scenarios)))
        steady_run = focus == 4
        near_stop_run = focus == 5
        self.stable[ids] = torch.where(focused, (focus == 1) | steady_run | near_stop_run, self.stable[ids])
        self.focus_low[ids] = .45 + .65 * torch.rand_like(draw)
        self.focus_high[ids] = 1.65 + .35 * torch.rand_like(draw)
        if self.focus_profile == 'endpoint':
            # Keep continuous coverage and explicitly sample the evaluation endpoints.
            anchor = draw.new_tensor([1.8, 1.9, 2.0])[torch.randint(3, draw.shape, device=draw.device)]
            self.focus_high[ids] = torch.where(torch.rand_like(draw) < .5, anchor, self.focus_high[ids])
            self.focus_low[ids] = torch.where(near_stop_run, .03 + .15 * torch.rand_like(draw), self.focus_low[ids])
        self.focus_speed_events[ids] = 0
        self.focus_gait_events[ids] = 0
        event = self._interval(focus, 4.7, 5.8)
        self.focus_gap[ids] = self._interval(focus, 4.2, 5.2)
        # Jitter gait relative to the speed ramp. The pair is reversed at the second event.
        offset = ((1.8 * torch.rand_like(draw) - .5) / self.dt).round().long()
        run_setup = (focus == 1) & (torch.rand_like(draw) < .5)
        same_speed_high = (focus == 2) & (torch.rand_like(draw) < .5)
        initial = torch.where(same_speed_high | steady_run, self.focus_high[ids], self.focus_low[ids])
        commands[:, 0] = torch.where(focused, initial, commands[:, 0])
        if self.focus_profile == 'endpoint':
            event = torch.where(near_stop_run, self._interval(focus, 1.4, 2.6), event)
        self.next_velocity[ids] = torch.where((focus == 2) | steady_run, 2**30,
                                             torch.where(focused, event, self.next_velocity[ids]))
        focus_switch = torch.where(focus == 3, event + offset, event)
        focus_switch = torch.where(focus == 1, torch.where(run_setup, self.next_switch[ids], 2**30), focus_switch)
        if self.focus_profile == 'endpoint':
            focus_switch = torch.where(steady_run, self.next_switch[ids], focus_switch)
            focus_switch = torch.where(near_stop_run, event + self._interval(focus, 0., .45), focus_switch)
        self.next_switch[ids] = torch.where(focused, focus_switch, self.next_switch[ids])
        self.first_target[ids] = torch.where(focused, 1, self.first_target[ids])

    def _advance_velocity(self, commands):
        self.velocity_progress.add_(self.dt/self.velocity_duration).clamp_(max=1.)
        commands[:,:3]=torch.lerp(self.velocity_start,self.velocity_target,self.velocity_progress[:,None])

    def step(self, steps, ready, commands, sample_events=True):
        if not sample_events:
            self._advance_velocity(commands)
            return self.no_switch, self.gait
        velocity_due=steps>=self.next_velocity
        count=int(velocity_due.sum())
        self.velocity_start[velocity_due]=commands[velocity_due,:3]
        draw=torch.rand(count,3,device=commands.device)
        target = flat_velocity_commands(draw, self.max_vx, self.min_vx)
        ramp = torch.rand(count, device=commands.device)
        duration = (.5 * ramp).clamp_min(self.dt)
        next_velocity = steps[velocity_due] + self._interval(steps[velocity_due], 3., 5.)
        if self.focus_fraction:
            focus = self.focus[velocity_due]
            focused = focus > 0
            first = self.focus_speed_events[velocity_due] == 0
            focus_target = self.velocity_start[velocity_due].clone()
            focus_target[:, 0] = torch.where(first, self.focus_high[velocity_due], self.focus_low[velocity_due])
            target = torch.where(focused[:, None], focus_target, target)
            next_velocity = torch.where(focused, torch.where(first & (focus < 4),
                self.next_velocity[velocity_due] + self.focus_gap[velocity_due], 2**30), next_velocity)
            self.focus_speed_events[velocity_due] += focused.long()
            self.focus_velocity_counts.add_(torch.bincount(focus, minlength=len(self.focus_scenarios)))
            duration = torch.where(focused, .1 + 1.1 * ramp, duration)
        self.velocity_target[velocity_due] = target
        self.velocity_duration[velocity_due] = duration
        self.velocity_progress[velocity_due]=0.
        self.next_velocity[velocity_due] = next_velocity
        self._advance_velocity(commands)
        due=(steps>=self.next_switch)&ready
        candidate=(self.gait+torch.randint(1,6,self.gait.shape,device=commands.device))%6
        candidate=torch.where(self.first,self.first_target,candidate)
        if self.focus_fraction:
            candidate = torch.where(self.focus > 0, 1 - self.gait, candidate)
        changed=due&(candidate!=self.gait)
        pairs=self.gait[changed]*6+candidate[changed]
        self.pair_counts.add_(torch.bincount(pairs,minlength=36).reshape(6,6))
        self.gait[changed]=candidate[changed]
        self.first[due]=False
        next_switch = steps[due] + self._interval(steps[due], *self.dwell)
        next_switch = torch.where(self.stable[due], 2**30, next_switch)
        if self.focus_fraction:
            focus = self.focus[due]
            first = self.focus_gait_events[due] == 0
            focus_next = torch.where(first & ((focus == 2) | (focus == 3)),
                                     self.next_switch[due] + self.focus_gap[due], 2**30)
            next_switch = torch.where(focus > 0, focus_next, next_switch)
            self.focus_gait_events[due] += (focus > 0).long()
            self.focus_switch_counts.add_(torch.bincount(self.focus[changed], minlength=len(self.focus_scenarios)))
        self.next_switch[due] = next_switch
        return changed,self.gait

    def statistics(self):
        matrix=self.pair_counts.cpu().tolist()
        result = dict(pair_counts=matrix,ordered_pairs_observed=int((self.pair_counts>0).sum()),
            total_switches=int(self.pair_counts.sum()),
            sampled_switching_episodes=int(self.reset_counts[0]),sampled_steady_episodes=int(self.reset_counts[1]),
            stable_fraction=self.stable_fraction,dwell_seconds=list(self.dwell),
            first_request_seconds=[2.6,3.6],velocity_change_interval_seconds=[3.,5.],
            velocity_ramp_seconds=[self.dt,.5], forward_command_m_s=[self.min_vx, self.max_vx])
        if self.focus_fraction:
            result['focused_curriculum'] = {
                'fraction': self.focus_fraction,
                'profile': self.focus_profile,
                'episodes': dict(zip(self.focus_scenarios, self.focus_counts.cpu().tolist())),
                'velocity_changes': dict(zip(self.focus_scenarios, self.focus_velocity_counts.cpu().tolist())),
                'gait_requests': dict(zip(self.focus_scenarios, self.focus_switch_counts.cpu().tolist())),
            }
        return result


class TrotRunCurriculum:
    """Train steady motion in two speed bands and bidirectional changes between them."""

    def __init__(self, commands, dt, dwell, min_vx, max_vx):
        self.dt = dt
        self.dwell = dwell
        self.min_vx = min_vx
        self.max_vx = max_vx
        self.gait = torch.zeros(len(commands), dtype=torch.long, device=commands.device)
        self.stable = self.gait.bool()
        self.next_velocity = self.gait.clone()
        self.start = commands[:, :3].clone()
        self.target = self.start.clone()
        self.duration = commands.new_full((len(commands),), dt)
        self.progress = commands.new_ones(len(commands))
        self.episode_counts = self.gait.new_zeros(4)
        self.pair_counts = self.gait.new_zeros(2, 2)

    def _draw_commands(self, gait):
        draw = torch.rand(len(gait), 3, device=gait.device)
        commands = flat_velocity_commands(draw, self.max_vx, self.min_vx)
        low = self.min_vx + (TROT_RUN_THRESHOLD - self.min_vx) * draw[:, 0]
        below_threshold = torch.nextafter(low.new_full((), TROT_RUN_THRESHOLD), low.new_zeros(()))
        low = low.minimum(below_threshold)
        high = TROT_RUN_THRESHOLD + (self.max_vx - TROT_RUN_THRESHOLD) * draw[:, 0]
        anchors = high.new_tensor([1.8, 1.9, 2.0]).clamp(max=self.max_vx)
        anchor = anchors[torch.randint(len(anchors), gait.shape, device=gait.device)]
        high = torch.where(torch.rand_like(high) < .5, anchor, high)
        commands[:, 0] = torch.where(gait.bool(), high, low)
        return commands

    def _dwell_steps(self, gait):
        low, high = self.dwell
        return ((low + (high - low) * torch.rand_like(gait, dtype=torch.float32)) / self.dt).ceil().long()

    def reset(self, ids, commands):
        # Equal sampling of steady Trot, steady Run, Trot→Run and Run→Trot.
        scenario = torch.randint(4, self.gait[ids].shape, device=self.gait.device)
        gait = scenario.remainder(2)
        self.gait[ids] = gait
        self.stable[ids] = scenario < 2
        self.episode_counts.add_(torch.bincount(scenario, minlength=4))
        commands[:, :3] = self._draw_commands(gait)
        self.start[ids] = self.target[ids] = commands[:, :3]
        self.progress[ids] = 1.
        self.next_velocity[ids] = self._dwell_steps(gait)

    def step(self, steps, ready, commands, sample_events=True):
        if sample_events:
            due = (steps >= self.next_velocity) & ready
            gait = self.gait[due]
            next_gait = torch.where(self.stable[due], gait, 1 - gait)
            self.start[due] = commands[due, :3]
            self.target[due] = self._draw_commands(next_gait)
            self.duration[due] = .1 + 1.1 * torch.rand_like(self.duration[due])
            self.progress[due] = 0.
            self.next_velocity[due] = steps[due] + self._dwell_steps(gait)
        self.progress.add_(self.dt / self.duration).clamp_(max=1.)
        commands[:, :3] = torch.lerp(self.start, self.target, self.progress[:, None])
        if not sample_events:
            return torch.zeros_like(ready), self.gait
        requested = (commands[:, 0] >= TROT_RUN_THRESHOLD).long()
        changed = ready & (requested != self.gait)
        pairs = self.gait[changed] * 2 + requested[changed]
        self.pair_counts.add_(torch.bincount(pairs, minlength=4).reshape(2, 2))
        self.gait[changed] = requested[changed]
        return changed, self.gait

    def statistics(self):
        return {
            'mode': 'trot-run', 'gait_order': ['trotting', 'running'],
            'forward_command_m_s': [self.min_vx, self.max_vx], 'switch_command_m_s': TROT_RUN_THRESHOLD,
            'dwell_seconds': list(self.dwell), 'velocity_ramp_seconds': [.1, 1.2],
            'episodes': dict(zip(('steady_trot', 'steady_run', 'accelerating', 'decelerating'),
                                 self.episode_counts.cpu().tolist())),
            'pair_counts': self.pair_counts.cpu().tolist(),
            'total_switches': int(self.pair_counts.sum()),
        }


class StandCurriculum(TransitionCurriculum):
    """Interleave the six moving gaits with actor-controlled stops and starts."""

    def __init__(self, commands, dt, stable_fraction, dwell, stand, max_vx=1.2, min_vx=.5,
                 focus_fraction=0., focus_profile='balanced'):
        super().__init__(commands, dt, stable_fraction, dwell, max_vx, min_vx, focus_fraction, focus_profile)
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
        stop_episode = (draw < .45) & (self.focus[ids] == 0)
        cold_stand = (draw < .15) & stop_episode
        self.stop_episode[ids] = stop_episode
        self.stop_step[ids] = torch.where(cold_stand, 0, self._interval(self.gait[ids], 2.8, 4.2))
        self.restart_step[ids] = self.stop_step[ids] + self._interval(self.gait[ids], 2.6, 3.5)
        self.second_stop_step[ids] = self.restart_step[ids] + self._interval(self.gait[ids], 3.0, 4.5)
        self.next_switch[ids] = torch.where(stop_episode, 2**30, self.next_switch[ids])
        self.next_velocity[ids] = torch.where(stop_episode, 2**30, self.next_velocity[ids])
        self.stand.reset_selected(ids, commands)
        self.stand.start_standing(ids[cold_stand])
        self.cold_starts.add_(cold_stand.sum())

    def step(self, steps, ready, commands, sample_events=True):
        changed, gait = super().step(steps, ready, commands, sample_events)
        if sample_events:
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
