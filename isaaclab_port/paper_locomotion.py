"""Learning to Adapt's 69-D locomotion input, driven by the Go2 gait clock."""

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat


PAPER_LOCOMOTION_DIM = 69
PAPER_LOCOMOTION_HIDDEN = (512, 256, 128)
PAPER_LOCOMOTION_ACTIVATION = 'lrelu'


def smoothstep(value):
    return value.square() * (3. - 2. * value)


class PaperLocomotionObservation:
    def __init__(self, env, legs):
        self.env = env
        self.feet, _ = env.robot.find_bodies(env.foot_paths, preserve_order=True)
        self.hips, _ = env.robot.find_bodies([f'{leg}_hip' for leg in legs], preserve_order=True)
        self.was_stance = torch.ones((env.num_envs, 4), dtype=torch.bool, device=env.device)
        self.reference_world = env.commands.new_zeros(env.num_envs, 4, 3)
        self.lift_off = torch.zeros_like(self.reference_world)
        self.reference_xy = torch.zeros_like(self.reference_world[..., :2])
        self.cache = env.commands.new_zeros(env.num_envs, PAPER_LOCOMOTION_DIM)

    def observe(self, command):
        env = self.env
        data = env.robot.data
        origin = data.root_pos_w.torch
        quat = data.root_quat_w.torch
        angular = data.root_ang_vel_b.torch
        linear = data.root_lin_vel_b.torch
        surface = env.terrain.env_origins[:, 2:3]
        feet = data.body_link_pos_w.torch[:, self.feet]
        height = origin[:, 2:3] - surface
        phase, duty = env._foot_phase(), env.commands[:, 8:9]
        stance = phase < duty
        reference = self._reference(command, origin, quat, angular, linear, surface, height, feet, phase, duty, stance)
        gravity = data.projected_gravity_b.torch
        joints = data.joint_pos.torch[:, env.joints]
        joint_velocity = data.joint_vel.torch[:, env.joints]
        if env.locomotion_noise is not None:
            gravity, joints, joint_velocity = env.locomotion_noise.observe(gravity, joints, joint_velocity)
        contact = env.foot_forces()[..., 2].abs() > 1.
        # Released A1 field order. Both joint and foot order is FL, FR, RL, RR.
        self.cache.copy_(torch.cat((-gravity, joints, angular, joint_velocity, linear, command, env.torque,
                                    contact, height, stance, reference[..., 2], reference[..., 0],
                                    reference[..., 1]), dim=-1))
        return self.cache

    def _reference(self, command, origin, quat, angular, linear, surface, height, feet, phase, duty, stance):
        env = self.env
        reset = env.just_reset[:, None]
        root = origin[:, None]
        self.reference_world.copy_(torch.where(reset[..., None], feet, self.reference_world))
        self.reference_xy.copy_(torch.where(reset[..., None], feet[..., :2] - root[..., :2], self.reference_xy))
        lift = (self.was_stance & ~stance) | reset
        self.lift_off.copy_(torch.where(lift[..., None], self.reference_world, self.lift_off))
        self.was_stance.copy_(stance)

        # Raibert placement and turning correction use the Go2 hip geometry.
        rotation = quat[:, None].expand(-1, 4, -1)
        hips = quat_apply_inverse(rotation, env.robot.data.body_link_pos_w.torch[:, self.hips] - root)
        twist = torch.stack((-hips[..., 1], hips[..., 0]), dim=-1)
        measured = linear[:, None, :2] + angular[:, None, 2:3] * twist
        desired = command[:, None, :2] + command[:, None, 2:3] * twist
        stance_time = (duty / env.commands[:, 4:5])[:, :, None]
        turn = height[:, :, None] / 19.62 * linear[:, None, :2].flip(-1) * command[:, None, 2:3]
        limits = command.new_tensor([.30, .20])
        placement = (.5 * stance_time * measured + .03 * (measured - desired) + turn).clamp(-limits, limits)
        relative = torch.cat((hips[..., :2] + placement, torch.zeros_like(hips[..., 2:3])), dim=-1)
        target = root + quat_apply(yaw_quat(quat)[:, None].expand_as(rotation), relative)
        target[..., 2] = surface + .02

        swing = ((phase - duty) / (1. - duty)).clamp(0., 1.)
        xy = torch.lerp(self.lift_off[..., :2], target[..., :2], smoothstep(swing)[..., None])
        apex = self.lift_off[..., 2] + .3 * env.cfg.robot.init_state.pos[2]
        z = torch.where(swing < .5, torch.lerp(self.lift_off[..., 2], apex, smoothstep((2. * swing).clamp(max=1.))),
                        torch.lerp(apex, target[..., 2], smoothstep((2. * swing - 1.).clamp(min=0.))))
        self.reference_world[..., :2].copy_(torch.where(stance[..., None], self.reference_world[..., :2], xy))
        self.reference_world[..., 2].copy_(torch.where(stance, feet[..., 2], z))
        self.reference_xy.copy_(torch.where(stance[..., None], self.reference_xy, xy - root[..., :2]))
        return torch.cat((self.reference_xy, (self.reference_world[..., 2] - surface)[..., None]), dim=-1)
