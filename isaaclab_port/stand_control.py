"""Smooth handover between the WTW actor and the nominal standing controller."""
import torch


def smoothstep(value):
    value = value.clamp(0., 1.)
    return value.square() * (3. - 2. * value)


class StandControl:
    def __init__(self, commands):
        self.requested = torch.zeros(len(commands), dtype=torch.bool, device=commands.device)
        self.progress = commands.new_zeros(len(commands))
        self.weight = self.progress.clone()
        self.drive = commands[:, :3].clone()
        self.brake_from = self.drive.clone()

    @property
    def settled(self):
        return (self.progress == 0.) | (self.progress == 1.)

    def request(self, stand, ready):
        change = ready & self.settled & (stand != self.requested)
        start_brake = change & stand
        self.brake_from[start_brake] = self.drive[start_brake]
        self.requested.copy_(torch.where(change, stand, self.requested))
        return change

    def advance(self, command, dt):
        # Brake on Trot for 0.6 s before handing support to PD over 0.6 s.
        # When leaving Stand, overlap velocity and actor ramps as in Trot boot.
        increment = dt / 1.2
        self.progress.add_(torch.where(self.requested, increment, -increment)).clamp_(0., 1.)
        self.progress.masked_fill_(self.progress > 1. - 1e-6, 1.)
        self.progress.masked_fill_(self.progress < 1e-6, 0.)
        brake = 1. - smoothstep(2. * self.progress)
        walk = 1. - smoothstep(self.progress)
        mix = torch.where(self.requested, smoothstep(2. * self.progress - 1.), 1. - walk)
        self.weight.copy_(mix)
        self.drive.copy_(torch.where(self.requested[:, None], self.brake_from * brake[:, None], command * walk[:, None]))

    def reset(self, ids, commands):
        self.reset_selected(ids, commands[ids])

    def reset_selected(self, ids, selected_commands):
        self.requested[ids] = False
        self.progress[ids] = 0.
        self.weight[ids] = 0.
        self.drive[ids] = self.brake_from[ids] = selected_commands[:, :3]

    def start_standing(self, ids):
        self.requested[ids] = True
        self.progress[ids] = 1.
        self.weight[ids] = 1.
        self.drive[ids] = 0.
