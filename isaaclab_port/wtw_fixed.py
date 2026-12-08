"""WTW-style reward, per-gait curriculum, and context adaptation for fixed gait episodes."""

import math

import torch
import torch.nn.functional as F

from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from rsl_rl.algorithms import PPO


class WtwPPO(PPO):
    """Fit the WTW adaptation branch to the observed simulation context."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.adaptation_optimizer = torch.optim.Adam(self._raw_actor.mlp.adaptation.parameters(), lr=1.e-3)

    def update(self):
        losses = super().update()
        observations = self.storage.observations.flatten(0, 1)
        context = observations["privileged"]
        losses_adaptation = context.new_zeros(())
        order = torch.randperm(len(context), device=context.device)
        for _ in range(self.num_learning_epochs):
            for batch in order.tensor_split(self.num_mini_batches):
                train = batch[:max(1, int(.8 * len(batch)))]
                estimate = self._raw_actor.mlp.adaptation(observations["policy"][train])
                loss = F.mse_loss(estimate, context[train])
                self.adaptation_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.adaptation_optimizer.step()
                losses_adaptation += loss.detach()
        losses["adaptation"] = float(losses_adaptation / (self.num_learning_epochs * self.num_mini_batches))
        return losses

    def save(self):
        return {**super().save(), "adaptation_optimizer_state_dict": self.adaptation_optimizer.state_dict()}

    def load(self, loaded_dict, load_cfg, strict):
        restore = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("optimizer"):
            self.adaptation_optimizer.load_state_dict(loaded_dict["adaptation_optimizer_state_dict"])
            self.learning_rate = self.optimizer.param_groups[0]["lr"]
        return restore


class WtwFixedTraining:
    """Update the command bins within the current gait and choose a gait only on reset."""

    def __init__(self, env):
        from domain_randomization import foot_materials

        self.env = env
        device = env.device
        dtype = env.commands.dtype
        self.gait = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        self.episode_counts = self.gait.new_zeros(len(env.training_gait_table))
        self.bin = self.gait.clone()
        self.command_steps = self.gait.clone()
        self.quality = env.commands.new_zeros(env.num_envs, 4)
        self.interval = round(10. / env.step_dt)
        if env.cfg.wtw_paper_config:
            self.thresholds = env.commands.new_tensor([.8, .7, .95, .95])
            self.bin_size = env.commands.new_tensor([.5, .5])
            forward = torch.arange(-2.75, 3., .5, device=device, dtype=dtype)
            yaw_rate = torch.arange(-4.75, 5., .5, device=device, dtype=dtype)
        else:
            self.thresholds = env.commands.new_tensor([.8, .7, .9, .9])
            self.bin_size = env.commands.new_tensor([2 * env.cfg.lowlevel_vx_max / 21, 4. / 21])
            axis = torch.arange(21, device=device, dtype=dtype) - 10
            forward, yaw_rate = axis * self.bin_size[0], axis * self.bin_size[1]
        self.centers = torch.cartesian_prod(forward, yaw_rate)
        initial = (self.centers.abs() <= 1.).all(-1).to(dtype)
        self.weights = initial.repeat(len(self.episode_counts), 1)
        self.neighbors = ((self.centers[:, None] - self.centers[None, :]).abs() <= .55).all(-1)
        self.feet_ids, _ = env.robot.find_bodies(env.foot_paths, preserve_order=True)
        sensors = env.contacts.keys()
        self.collision_links = tuple(name for name in sensors if name.endswith(("_thigh", "_calf")))
        self.previous_contacts = torch.zeros(env.num_envs, 4, dtype=torch.bool, device=device)
        self.last_target = env.actions.clone()
        self.older_target = env.actions.clone()
        self.last_velocity = env.actions.clone()
        self.frequency_ranges = env.commands.new_tensor([[2., 4.], [2., 4.], [2., 4.],
                                                         [2., 3.], [2., 4.], [3.5, 4.], [2., 4.]])
        materials = foot_materials(env).to(device).mean(1)
        self.privileged = torch.stack((2. * materials[:, 0] - 1., 2. * materials[:, 2] - 1.), -1)

    def _resample(self, ids):
        if len(ids) == 0:
            return
        env = self.env
        bins = torch.multinomial(self.weights[self.gait[ids]], 1).squeeze(-1)
        self.bin[ids] = bins
        draws = torch.rand(len(ids), 8, device=env.device)
        vx_yaw = self.centers[bins] + (draws[:, :2] - .5) * self.bin_size
        command = env.commands[ids]
        command[:, 0] = vx_yaw[:, 0]
        command[:, 1] = 1.2 * draws[:, 2] - .6
        still = command[:, :2].norm(dim=-1) < .2
        command[still, :2] = 0.
        command[:, 2] = vx_yaw[:, 1]
        command[:, 3] = -.25 + .40 * draws[:, 3]
        command[:, 9] = .03 + .32 * draws[:, 4]
        command[:, 10] = -.4 + .8 * draws[:, 5]
        command[:, 12] = .10 + .35 * draws[:, 6]
        command[:, 13] = .35 + .10 * draws[:, 7]
        env.commands[ids] = command
        self.quality[ids] = 0.
        self.command_steps[ids] = 0

    def _update_bins(self, ids):
        if len(ids) == 0:
            return
        steps = self.command_steps[ids]
        quality = self.quality[ids] / steps[:, None].clamp_min(1)
        success = ids[(steps >= self.interval) & (quality >= self.thresholds).all(-1)]
        gait, bins = self.gait[success], self.bin[success]
        # A successful command raises its bin and nearby bins by the original increments.
        count = torch.zeros_like(self.weights).index_add_(0, gait, .2 * self.neighbors[bins].float())
        self.weights.add_(count).clamp_(max=1.)

    def reset(self, ids):
        self._update_bins(ids)
        env = self.env
        gait = torch.randint(len(self.episode_counts), (len(ids),), device=env.device)
        self.gait[ids] = gait
        self.episode_counts.add_(torch.bincount(gait, minlength=len(self.episode_counts)))
        env.commands[ids, 4:9] = env.training_gait_table[gait]
        bounds = self.frequency_ranges[gait]
        env.commands[ids, 4] = torch.lerp(bounds[:, 0], bounds[:, 1], torch.rand_like(bounds[:, 0]))
        self.previous_contacts[ids] = False
        self.last_target[ids] = self.older_target[ids] = self.last_velocity[ids] = 0.
        self._resample(ids)

    def reward(self, linear, angular):
        env = self.env
        commands, dt = env.commands, env.step_dt
        data = env.robot.data
        foot_position = data.body_link_pos_w.torch[:, self.feet_ids]
        foot_velocity = data.body_link_lin_vel_w.torch[:, self.feet_ids]
        joint_velocity = data.joint_vel.torch[:, env.joints]
        forces = env.foot_forces()
        phase, duty = env._foot_phase(), commands[:, 8:9]
        warped = torch.where(phase < duty, .5 * phase / duty, .5 + .5 * (phase - duty) / (1. - duty))
        cdf = lambda x: .5 * (1. + torch.erf(x / (.07 * math.sqrt(2.))))
        stance = cdf(warped) * (1. - cdf(warped - .5)) + cdf(warped - 1.) * (1. - cdf(warped - 1.5))
        force_shape = ((1. - stance) * (-torch.expm1(-forces.square().sum(-1) / 100.))).mean(-1)
        velocity_shape = (stance * (-torch.expm1(-foot_velocity.square().sum(-1) / 10.))).mean(-1)
        tracking = torch.exp(-(commands[:, :2] - linear[:, :2]).square().sum(-1) / .25)
        yaw = torch.exp(-(commands[:, 2] - angular[:, 2]).square() / .25)
        self.quality.add_(torch.stack((tracking, yaw, 1. - force_shape, 1. - velocity_shape), dim=-1))
        self.command_steps.add_(1)

        pitch, roll = -commands[:, 10], -commands[:, 11]
        expected_gravity = torch.stack((pitch.sin(), -pitch.cos() * roll.sin()), dim=-1)
        orientation = (data.projected_gravity_b.torch[:, :2] - expected_gravity).square().sum(-1)
        root = data.root_pos_w.torch
        foot_height = foot_position[..., 2] - env.terrain.env_origins[:, 2:3]
        swing = 1. - (1. - 2. * (2. * phase - 1.).clamp(0., 1.)).abs()
        clearance = ((.02 + commands[:, 9:10] * swing - foot_height).square() * (1. - stance)).sum(-1)
        feet_local = quat_apply_inverse(yaw_quat(data.root_quat_w.torch)[:, None].expand(-1, 4, -1),
                                       foot_position - root[:, None])
        front = commands.new_tensor([1., 1., -1., -1.])
        left = commands.new_tensor([1., -1., 1., -1.])
        stride_phase = ((1. - 2. * phase).abs() - .5) * (.5 / commands[:, 4:5])
        desired_x = commands[:, 13:14] * .5 * front + stride_phase * commands[:, :1]
        desired_y = commands[:, 12:13] * .5 * left + stride_phase * commands[:, 2:3] * commands[:, 13:14] * .5 * front
        placement = ((feet_local[..., 0] - desired_x).square() + (feet_local[..., 1] - desired_y).square()).sum(-1)
        contacts = forces[..., 2] > 1.
        slip = ((contacts | self.previous_contacts) * foot_velocity[..., :2].square().sum(-1)).sum(-1)
        self.previous_contacts.copy_(contacts)
        target = env.target_offset
        age = env.control_steps
        smooth1 = (target - self.last_target).square().sum(-1) * (age > 1)
        smooth2 = (target - 2. * self.last_target + self.older_target).square().sum(-1) * (age > 2)
        self.older_target.copy_(self.last_target)
        self.last_target.copy_(target)
        acceleration = ((joint_velocity - self.last_velocity) / dt).square().sum(-1)
        self.last_velocity.copy_(joint_velocity)
        collision = torch.stack([env.contacts[k].data.net_forces_w.torch[:, 0].norm(dim=-1) > .1
                                 for k in self.collision_links], dim=-1).sum(-1)
        height = root[:, 2] - env.terrain.env_origins[:, 2]
        jump = 10. * (height - .30 - commands[:, 3]).square()
        positive = tracking + .5 * yaw
        negative = (4. * force_shape + 4. * velocity_shape + 30. * clearance + 10. * placement
                    + 5. * orientation + jump + .04 * slip + .1 * (smooth1 + smooth2)
                    + .02 * linear[:, 2].square() + .001 * angular[:, :2].square().sum(-1)
                    + .0001 * (env.torque.square().sum(-1) + joint_velocity.square().sum(-1))
                    + 2.5e-7 * acceleration + .01 * (env.actions - env.last_actions).square().sum(-1)
                    + 5. * collision)
        reward = dt * positive * torch.exp(-negative * dt / .02)
        env.extras["log"] = {"WTW/tracking": tracking.mean(), "WTW/stance_velocity": velocity_shape.mean(),
                             "WTW/swing_force": force_shape.mean(), "WTW/active_bin_fraction": (self.weights > 0.).float().mean()}
        for gait, name in enumerate(env.cfg.training_gait_profiles):
            mask = self.gait == gait
            env.extras["log"][f"WTW/{name}_tracking"] = (tracking * mask).sum() / mask.sum().clamp_min(1)
        done = env.reset_terminated | env.reset_time_outs
        due = ((self.command_steps >= self.interval) & ~done).nonzero().flatten()
        self._update_bins(due)
        self._resample(due)
        return reward

    def statistics(self):
        return {"episodes": dict(zip(self.env.cfg.training_gait_profiles, self.episode_counts.cpu().tolist())),
                "active_bins": (self.weights > 0.).sum(-1).cpu().tolist(), "command_interval_s": self.interval * self.env.step_dt}
