"""WTW-compatible BGS and TFGait transitions (no Isaac Sim imports).

BGS follows ihcr/learning_to_adapt's BIOSYNCSTATIC source: nominal-height
Froude, rounded frame count, stance-duration stability and rounded increment.
TFGait follows section III-D, equations (4)-(6) of TASE.2024.3503277.
Both retain this project's WTW gait endpoints, observations and joint actor;
neither is a reproduction of the papers' complete locomotion framework.
"""
import math

import torch


def wtw_offsets(profiles):
    p,o,b = profiles[:,1:4].unbind(-1)
    return torch.stack((p+o+b,o,b,p),dim=-1)


def leg_offsets(profiles, method):
    """FL-referenced advances (BGS) or negative delays (TFGait)."""
    raw=wtw_offsets(profiles)
    if method == "tfgait":
        return -(raw[:,:1]-raw).remainder(1.)
    return (raw-raw[:,:1]).remainder(1.)


class GaitTransition:
    def __init__(self, profiles, dt, method, leg_length=.426, max_speed=2.5, nominal_height=.34):
        if method not in ("bgs", "tfgait"):
            raise ValueError(f"Unknown transition method: {method}")
        if any(not math.isfinite(v) or v <= 0 for v in (dt, leg_length, max_speed, nominal_height)):
            raise ValueError("Transition time step and physical scales must be finite and positive")
        self.method, self.dt = method, dt
        self.leg_length, self.max_speed, self.height = leg_length, max_speed, nominal_height
        self.source = profiles.clone()
        self.target = profiles.clone()
        self.profile = profiles.clone()
        self.progress = profiles.new_ones(len(profiles))
        self.duration = profiles.new_full((len(profiles),), dt)
        self.frames = profiles.new_ones(len(profiles))
        self.increment = profiles.new_ones(len(profiles))
        self.elapsed = profiles.new_zeros(len(profiles))
        self.clock_frequency = profiles[:, 0].clone()
        self.anchor = wtw_offsets(profiles)[:,0].clone()
        self.source_offsets = leg_offsets(profiles,method)
        self.target_offsets = self.source_offsets.clone()
        self.foot_offsets = self.source_offsets + self.anchor[:,None]

    @property
    def ready(self):
        return self.progress >= 1. - 1e-6

    def reset(self, ids, profiles):
        for value in (self.source, self.target, self.profile):
            value[ids] = profiles
        self.progress[ids] = 1.
        self.elapsed[ids] = 0.
        self.duration[ids] = self.dt
        self.frames[ids] = self.increment[ids] = 1.
        self.clock_frequency[ids] = profiles[..., 0]
        self.anchor[ids] = wtw_offsets(profiles)[:,0]
        self.source_offsets[ids] = self.target_offsets[ids] = leg_offsets(profiles,self.method)
        self.foot_offsets[ids] = self.source_offsets[ids] + self.anchor[ids,None]

    def begin(self, source, target, changed, measured_speed, command_speed):
        """Latch a new transition; callers must not retarget an unfinished one."""
        if not bool(changed.any()):
            return
        if bool((changed & ~self.ready).any()):
            raise ValueError("Cannot retarget an unfinished gait transition")
        p0, p1 = source[:, 0].reciprocal(), target[:, 0].reciprocal()
        if self.method == "tfgait":
            # Clamp the speed to the configured validity domain. Without this
            # explicit engineering bound, an outlier can make eq. (5) negative.
            fr = measured_speed.clamp(0., self.max_speed).square() / (9.81 * self.leg_length)
            fr_max = self.max_speed**2 / (9.81 * self.leg_length)
            duration = (.5 * (p0 + p1) * (1. - fr / (fr_max + 1.))).clamp_min(self.dt)
            frames = duration / self.dt
            increment = torch.ones_like(frames)
        else:
            # Deliberately use the released C++ implementation's stance time
            # (period*duty), not the paper text's frequency-only shorthand.
            fr = command_speed.square() / (9.81 * self.height)
            frames = (.5 * (p0 + p1) / self.dt * (-2. * fr).exp() + .5).floor().clamp_min(1.)
            ratio = ((p0 * source[:, 4]) / (p1 * target[:, 4])).square()
            # C++ std::round rounds positive ties upwards, unlike torch.round.
            increment = (1. + ratio + .5).floor().minimum(frames).clamp_min(1.)
            duration = (frames / increment).ceil() * self.dt
        self.source[changed] = source[changed]
        self.target[changed] = target[changed]
        self.profile[changed] = source[changed]
        self.source_offsets[changed] = leg_offsets(source[changed],self.method)
        self.target_offsets[changed] = leg_offsets(target[changed],self.method)
        self.progress[changed] = 0.
        self.elapsed[changed] = 0.
        self.frames[changed] = frames[changed]
        self.increment[changed] = increment[changed]
        self.duration[changed] = duration[changed]

    def advance(self):
        active = ~self.ready
        self.elapsed.add_(self.dt * active)
        self.progress.add_(self.increment / self.frames * active).clamp_(max=1.)
        w = self.progress
        period = torch.lerp(self.source[:, 0].reciprocal(), self.target[:, 0].reciprocal(), w)
        self.profile.copy_(torch.lerp(self.source, self.target, w[:, None]))
        self.profile[:, 0] = period.reciprocal()
        # The original WTW three command coordinates are kept for actor
        # compatibility. The four physical clock offsets are interpolated in
        # the paper's FL-reference frame, not these three command coordinates.
        self.profile[:, 1:4].remainder_(1.)
        self.foot_offsets.copy_(torch.lerp(self.source_offsets,self.target_offsets,w[:,None])+self.anchor[:,None])
        if self.method == "bgs":
            # The C++ phase increment blends dt/T, while commanded period
            # blends T. Keep these two quantities distinct during transition.
            self.clock_frequency.copy_(torch.lerp(self.source[:, 0], self.target[:, 0], w))
        else:
            self.clock_frequency.copy_(self.profile[:, 0])
        return self.profile, self.clock_frequency
