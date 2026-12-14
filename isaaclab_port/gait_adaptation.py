"""Train an event-rate gait selector over the frozen Walk These Ways controller."""
import math
from pathlib import Path

import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.models import MLPModel
from rsl_rl.modules.distribution import Distribution
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict
from torch import nn
from torch.distributions import Categorical, kl_divergence

from gait_profiles import ADAPT_GAITS
from go2_env import Go2Env
import v8_selector

NUM_GAITS = len(ADAPT_GAITS)
PAPER_V3 = {
    "vx_bins_m_s": (.5, .75, 1.2, 2.),
    "tracking_scales": (.25, .20, .50),  # vx, vy, yaw rate
    "tracking_weights": (.55, .10, .05),
    "cot_scale": 5.,
    "cot_weight": .25,
}
PAPER_V4 = {
    "transition_speed_m_s": (1.0, 1.8),
    "forward_tracking_weights": (.85, 1.25),
    "cot_weights": (1.15, .15),
    "torque_contact_work_weights": (.55, .65, .12),
    "high_speed_shortfall_weight": 3.,
    "fall_penalty": 8.,
}
FIXED_METRICS = {
    "forward_tracking_weight": .85,
    "cot_weight": .60,
    "torque_contact_work_weights": (.55, .65, .10),
    "forward_error_weight": 3.,
    "fall_penalty": 8.,
}
FIXED_POWER = {"tracking_scales": (.25, .20, .50), "tracking_weights": (1., .25, .10),
               "power_weight": .10, "tilt_weight": 1., "body_rate_weight": .08,
               "survival_reward_per_s": 2., "fall_penalty": 2., "switch_cost": .01}
FIXED_POWER_V8 = {**FIXED_POWER, "tracking_weights": (1., .125, .05), "power_weight": .08, "switch_cost": .003}
FIXED_POWER_PROFILES = {"fixed-power": FIXED_POWER, "fixed-power-v8": FIXED_POWER_V8}
V9_FLAT_REWARD = {
    "forward_tracking_weight": 2.40,
    "forward_tracking_scale_m_s": .20,
    "lateral_tracking_weight": .10,
    "lateral_tracking_scale_m_s": .20,
    "yaw_tracking_weight": .05,
    "yaw_tracking_scale_rad_s": .50,
    "cot_weight": .10,
    "cot_scale": 5.,
    "torque_saturation_weight": .10,
    "contact_phase_weight": 2.15,
    "external_work_weight": .10,
    "stand_mismatch_penalty": 4.,
    "switch_weight": .40,
}
V9_COMMAND_SAMPLING = {
    "moving_forward_m_s": (0., 2.),
    "moving_speed_distribution": "uniform",
    "zero_command_probability": .10,
    "command_interval_s": 4.,
    "ramp_duration_s": (0., .5),
    "lateral_command_m_s": (-.06, .06),
    "yaw_rate_command_rad_s": (-.12, .12),
}
HIGH_SPEED_CURRICULUM = {
    "vx_bins_m_s": (.5, .8, 1.5, 1.8, 2.2),
    "moving_bin_weights": (20, 15, 15, 20),
}
RECOVERY_GAITS = ("bounding", "pronking", "limping", "hopping")
PAPER_V3_REWARD_TERMS = ("forward_tracking", "lateral_tracking", "yaw_rate_tracking", "cot_reward",
                         "torque_saturation_reward", "contact_reward", "external_work_reward",
                         "stand_penalty", "switch_penalty")
PAPER_V4_REWARD_TERMS = (*PAPER_V3_REWARD_TERMS, "underspeed_penalty", "fall_penalty")
FIXED_METRIC_TERMS = (*PAPER_V3_REWARD_TERMS, "forward_error_penalty", "fall_penalty")


def paper_psi(value):
    """Normalization shared by equations (7) and (14)–(15)."""
    return 1. - torch.tanh(value.square())


class GaitArgmax(nn.Module):
    def forward(self, logits):
        return logits.argmax(-1, keepdim=True).to(logits.dtype)


class GaitCategorical(Distribution):
    """RSL-RL model head with six logits and one stored action index."""

    def __init__(self, output_dim, gait_count=NUM_GAITS):
        super().__init__(output_dim)
        self.gait_count = gait_count

    @property
    def input_dim(self):
        return self.gait_count

    def update(self, mlp_output):
        self.distribution = Categorical(logits=mlp_output)

    def sample(self):
        return self.distribution.sample().unsqueeze(-1).float()

    def deterministic_output(self, mlp_output):
        return mlp_output.argmax(-1, keepdim=True).to(mlp_output.dtype)

    def as_deterministic_output_module(self):
        return GaitArgmax()

    @property
    def mean(self):
        values = torch.arange(self.distribution.probs.shape[-1], device=self.distribution.probs.device)
        return (self.distribution.probs * values).sum(-1, keepdim=True)

    @property
    def std(self):
        values = torch.arange(self.distribution.probs.shape[-1], device=self.distribution.probs.device)
        variance = (self.distribution.probs * (values - self.mean).square()).sum(-1, keepdim=True)
        return variance.sqrt()

    @property
    def entropy(self):
        return self.distribution.entropy()

    @property
    def params(self):
        return (self.distribution.logits,)

    def log_prob(self, outputs):
        return self.distribution.log_prob(outputs.squeeze(-1).long())

    def kl_divergence(self, old_params, new_params):
        return kl_divergence(Categorical(logits=old_params[0]), Categorical(logits=new_params[0]))


class StandGaitCategorical(GaitCategorical):
    @property
    def input_dim(self):
        return NUM_GAITS + 1


class TransitionMaskedGaitActor(MLPModel):
    """Keep the current gait while the scheduler cannot accept a new one."""

    def gait_logits(self, obs):
        return self.mlp(self.get_latent(obs))

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        if masks is not None:
            obs = unpad_trajectories(obs, masks)
        logits = self.gait_logits(obs)
        logits = logits.masked_fill(~obs["gait_mask"], torch.finfo(logits.dtype).min)
        if stochastic_output:
            self.distribution.update(logits)
            return self.distribution.sample()
        return self.distribution.deterministic_output(logits)


class ReleasedTransitionMaskedGaitActor(TransitionMaskedGaitActor):
    """Keep the full published network and expose only the configured gaits."""

    def __init__(self, *args, action_names, **kwargs):
        from learning_to_adapt_selector import ACTION_NAMES

        super().__init__(*args, **kwargs)
        self.register_buffer("paper_action_indices",
                             torch.tensor([ACTION_NAMES.index(name) for name in action_names]))

    def gait_logits(self, obs):
        return super().gait_logits(obs).index_select(-1, self.paper_action_indices)


def configure_adapt_terrain(cfg, seed):
    from isaaclab.terrains import HfRandomUniformTerrainCfg, MeshPlaneTerrainCfg, TerrainGeneratorCfg

    cfg.terrain.terrain_type = "generator"
    if cfg.terrain_profile == "paper-fractal":
        from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
        from terrain_profiles import PAPER_TERRAIN_HEIGHTS, paper_fractal_terrain

        cfg.terrain.max_init_terrain_level = len(PAPER_TERRAIN_HEIGHTS) - 1
        cfg.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=seed, size=(16., 16.), border_width=10., num_rows=len(PAPER_TERRAIN_HEIGHTS), num_cols=6,
            horizontal_scale=.10, vertical_scale=.002, curriculum=True,
            sub_terrains={"fractal": HfTerrainBaseCfg(function=paper_fractal_terrain, border_width=.3)},
        )
        return
    if cfg.terrain_profile == "flat-fractal":
        from isaaclab.terrains.height_field.hf_terrains_cfg import HfTerrainBaseCfg
        from terrain_profiles import mixed_fractal_terrain

        cfg.terrain.max_init_terrain_level = 3
        cfg.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=seed, size=(16., 16.), border_width=10., num_rows=4, num_cols=6,
            horizontal_scale=.10, vertical_scale=.002, curriculum=True,
            sub_terrains={
                "flat": MeshPlaneTerrainCfg(proportion=.5),
                "fractal": HfTerrainBaseCfg(
                    function=mixed_fractal_terrain, proportion=.5, border_width=.3,
                ),
            },
        )
        return
    cfg.terrain.terrain_generator = TerrainGeneratorCfg(
        seed=seed, size=(12., 12.), border_width=10., num_rows=4, num_cols=6,
        horizontal_scale=.1, vertical_scale=.005, curriculum=True,
        sub_terrains={
            "flat": MeshPlaneTerrainCfg(proportion=.34),
            "rough": HfRandomUniformTerrainCfg(
                proportion=.66, noise_range=(.01, .08), noise_step=.005, downsampled_scale=.3, border_width=.3,
            ),
        },
    )
    if cfg.terrain_profile == "challenging":
        cfg.terrain.max_init_terrain_level = 0
        from isaaclab.terrains import HfPyramidStairsTerrainCfg, HfDiscreteObstaclesTerrainCfg
        from terrain_profiles import curriculum_rough
        cfg.terrain.terrain_generator.sub_terrains = {
            "flat": MeshPlaneTerrainCfg(proportion=1/6),
            "rough": HfRandomUniformTerrainCfg(proportion=2/6, function=curriculum_rough,
                noise_range=(.025, .12), noise_step=.005, downsampled_scale=.25, border_width=.3),
            "stairs_down": HfPyramidStairsTerrainCfg(proportion=1/6,
                step_height_range=(.035, .09), step_width=.35, platform_width=1.5, border_width=.3),
            "stairs_up": HfPyramidStairsTerrainCfg(proportion=1/6, inverted=True,
                step_height_range=(.035, .09), step_width=.35, platform_width=1.5, border_width=.3),
            "obstacles": HfDiscreteObstaclesTerrainCfg(proportion=1/6,
                obstacle_height_range=(.035, .12), obstacle_width_range=(.25, .65),
                num_obstacles=60, platform_width=1.5, border_width=.3),
        }


class AdaptationEnv(Go2Env):
    def __init__(self, cfg, commands, motor, randomize_commands, render_mode=None, gait_profiles=ADAPT_GAITS,
                 forward_tracking_weight=None, high_speed_curriculum=False, zero_to_two=False,
                 stand_mismatch_weight=0., v8_curriculum=False, pause_transition_reward=False,
                 paper_contact_weight=0., paper_low_speed_tracking_weight=0.):
        super().__init__(cfg, commands, motor, render_mode=render_mode)
        self.gait_profiles = gait_profiles
        self.stand_index = len(gait_profiles)
        self.randomize_commands = randomize_commands
        self.stand_mismatch_weight = stand_mismatch_weight
        self.paper_commands = randomize_commands and cfg.terrain_profile == "paper-fractal"
        self.v8_reward_settings = v8_selector.REWARD_PROFILES.get(cfg.selector_reward)
        self.v8_weighted = cfg.selector_reward == "v8-weighted"
        self.transition_reward_paused = (
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device) if pause_transition_reward else None
        )
        self.v8_curriculum = v8_curriculum
        self.paper_contact_weight = paper_contact_weight
        self.paper_low_speed_tracking_weight = paper_low_speed_tracking_weight
        self.ramped_commands = self.paper_commands or (randomize_commands and self.v8_curriculum)
        self.speed_weighted_reward = cfg.selector_reward == "paper-v4"
        self.fixed_metric_reward = cfg.selector_reward == "fixed-metrics"
        self.v9_fixed_reward = cfg.selector_reward == "v9-flat"
        self.uses_axis_tracking = cfg.selector_reward in ("paper-v3", "paper-v4", "fixed-metrics")
        self.uses_paper_reward = cfg.selector_reward in ("paper", "v9-flat") or self.uses_axis_tracking
        self.reward_term_names = PAPER_V4_REWARD_TERMS if self.speed_weighted_reward else PAPER_V3_REWARD_TERMS
        if self.fixed_metric_reward:
            self.reward_term_names = FIXED_METRIC_TERMS
        self.vx_bins = None
        self.vx_bin_cdf = None
        high_speed_curriculum = high_speed_curriculum or self.speed_weighted_reward
        if (randomize_commands and (not self.paper_commands or high_speed_curriculum)
                and (self.uses_paper_reward or cfg.selector_reward == "physical")):
            bins = PAPER_V3["vx_bins_m_s"] if self.uses_axis_tracking else (.5, .72, 1.05, 1.2)
            if high_speed_curriculum:
                bins = HIGH_SPEED_CURRICULUM["vx_bins_m_s"]
                cumulative = self.commands.new_tensor(HIGH_SPEED_CURRICULUM["moving_bin_weights"]).cumsum(0)
                self.vx_bin_cdf = cumulative[:-1] / cumulative[-1]
            self.vx_bins = self.commands.new_tensor(bins)
        if randomize_commands and zero_to_two:
            self.vx_bins = self.commands.new_tensor((0., .5, 1., 1.5, 2.))
        if self.v8_curriculum and randomize_commands:
            if self.v9_fixed_reward:
                self.vx_bins = self.commands.new_tensor((0., .5, 1., 1.5, 2.))
                self.vx_bin_cdf = None
            else:
                self.vx_bins = self.commands.new_tensor(v8_selector.CURRICULUM["forward_bins_m_s"])
                weights = self.commands.new_tensor(v8_selector.CURRICULUM["forward_bin_weights"]).cumsum(0)
                self.vx_bin_cdf = weights[:-1] / weights[-1]
        if self.uses_axis_tracking:
            weights = PAPER_V3["tracking_weights"]
            if forward_tracking_weight is not None:
                weights = (forward_tracking_weight, *weights[1:])
            if self.fixed_metric_reward:
                weights = (FIXED_METRICS["forward_tracking_weight"], *weights[1:])
            self.paper_reward_settings = {**PAPER_V3, "tracking_weights": weights}
            if high_speed_curriculum:
                self.paper_reward_settings.update(HIGH_SPEED_CURRICULUM)
            if self.paper_commands and not high_speed_curriculum:
                self.paper_reward_settings["vx_bins_m_s"] = (0., 1.5)
            self.tracking_scales = self.commands.new_tensor(PAPER_V3["tracking_scales"])
            self.tracking_weights = self.commands.new_tensor(weights)
        if self.speed_weighted_reward:
            del self.paper_reward_settings["tracking_weights"], self.paper_reward_settings["cot_weight"]
            self.paper_reward_settings["lateral_yaw_tracking_weights"] = weights[1:]
            self.paper_reward_settings.update(PAPER_V4)
            self.torque_contact_work_weights = self.commands.new_tensor(PAPER_V4["torque_contact_work_weights"])
        if self.fixed_metric_reward:
            self.paper_reward_settings.update(FIXED_METRICS)
            self.torque_contact_work_weights = self.commands.new_tensor(FIXED_METRICS["torque_contact_work_weights"])
        self.start_commands = self.commands[0].clone()
        self.mass = self.robot.data.body_mass.torch.sum(-1)
        self.fixed_power_settings = FIXED_POWER_PROFILES.get(cfg.selector_reward)
        if self.fixed_power_settings is not None:
            self.power_tracking_scales = self.commands.new_tensor(self.fixed_power_settings["tracking_scales"])
            self.power_tracking_weights = self.commands.new_tensor(self.fixed_power_settings["tracking_weights"])
        self.energy = self._body_energy()
        self.command_rate = torch.zeros_like(self.commands[:, :3])
        if self.ramped_commands:
            self.command_target = torch.zeros_like(self.command_rate)
            self.command_increment = torch.zeros_like(self.command_rate)
            self.command_ticks_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.metrics = torch.zeros(self.num_envs, 4, device=self.device)
        self.foot_body_ids, _ = self.robot.find_bodies(self.foot_paths, preserve_order=True)
        if self.uses_paper_reward or self.v8_weighted:
            base_ids, _ = self.robot.find_bodies("base")
            self.base_inertia = self.robot.data.body_inertia.torch[:, base_ids[0]].reshape(-1, 3, 3).clone()
            slowest_frequency = min(gait[0] for gait in gait_profiles.values())
            history_size = round(1. / (self.step_dt * slowest_frequency)) + 1
            self.work_history = self.commands.new_zeros(self.num_envs, history_size)
        if self.uses_paper_reward:
            self.paper_action = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.paper_switched = torch.zeros_like(self.paper_action, dtype=torch.bool)
        self.paper_stand_handoff = (torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                                     if self.v8_curriculum and cfg.selector_reward in ("paper", "v9-flat") and cfg.enable_stand
                                     else None)
        if self.v8_weighted:
            self.preference_mix = self.commands.new_zeros(self.num_envs, 2)
            self.accepted_switch = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def body_clearance(self):
        data = self.robot.data
        # A proprioceptive leg-extension proxy; it is not a terrain height scan.
        return data.root_pos_w.torch[:,2] - data.body_pos_w.torch[:,self.foot_body_ids,2].amin(-1)

    def _body_energy(self):
        data = self.robot.data
        lin, ang = data.root_lin_vel_b.torch, data.root_ang_vel_b.torch
        # Per-unit-mass proxy using base kinetic energy and gravitational potential.
        return torch.stack((.5 * (lin.square().sum(-1) + .2**2 * ang.square().sum(-1)),
                            9.81 * data.root_pos_w.torch[:, 2]), dim=-1)

    def _get_dones(self):
        # Parent captures telemetry before automatic resets. A flipped robot
        # must not survive simply because its base collision force is small.
        fell, timeout = super()._get_dones()
        data = self.robot.data
        local = data.root_pos_w.torch - self.terrain.env_origins
        if self.cfg.terrain_profile in ("challenging", "paper-fractal"):
            # The center origin is above lower stair treads. Comparing base z
            # with that fixed height would falsely terminate healthy descents.
            fell = (self.replay_state[:,4] > 1.) | (self.body_clearance() < .05)
        else:
            fell |= local[:, 2] < .05
        fell |= -data.projected_gravity_b.torch[:, 2] < .5
        return fell, timeout

    def _get_rewards(self):
        data = self.robot.data
        linear, angular = data.root_lin_vel_b.torch, data.root_ang_vel_b.torch
        measured = torch.cat((linear[:, :2], angular[:, 2:]), -1)
        error = measured - self.commands[:, :3]
        if self.v8_reward_settings is not None:
            reward_dt = self.step_dt
            if self.transition_reward_paused is not None:
                reward_dt = self.step_dt * ~self.transition_reward_paused
            self.v8_terms = v8_selector.reward_terms(error, data.projected_gravity_b.torch,
                angular, self.torque, data.joint_vel.torch[:, self.joints], self.mass,
                self.reset_terminated, reward_dt, self.v8_reward_settings, linear[:, 0])
            if self.v8_weighted:
                self._update_paper_metrics(self.replay_contacts, self.replay_stance)
                self.v8_terms["switch"] = (-self.step_dt * self.v8_reward_settings["paper_switch_weight"]
                    * paper_psi(self.metrics.sum(-1)) * self.accepted_switch)
                self.v8_terms["gait_preference"] = v8_selector.gait_preference_bonus(
                    self.commands[:, 0], error[:, 0], self.preference_mix, self.replay_upright, angular,
                    self.reset_terminated, self.step_dt, self.v8_reward_settings)
            return reward_dt * self.v8_reward_settings["survival_per_s"] + sum(self.v8_terms.values())
        if self.uses_paper_reward:
            return self._paper_reward(error)
        if self.fixed_power_settings is not None:
            settings = self.fixed_power_settings
            tracking_terms = (error / self.power_tracking_scales).square() * self.power_tracking_weights
            tracking = tracking_terms.sum(-1)
            dq = data.joint_vel.torch[:, self.joints]
            power = (self.torque * dq + .3 * self.torque.square()).clamp_min(0.).sum(-1) / (self.mass * 9.81)
            tilt = data.projected_gravity_b.torch[:, :2].square().sum(-1)
            rate = angular[:, :2].square().sum(-1)
            stability = settings["tilt_weight"] * tilt + settings["body_rate_weight"] * rate
            speed = self.commands[:, :2].norm(dim=-1)
            self.metrics[:, 0] = torch.where(speed > .05, power / speed.clamp_min(.05), 0.)
            reward = settings["survival_reward_per_s"] - tracking - settings["power_weight"] * power - stability
            fall_cost = settings["fall_penalty"] * self.reset_terminated.float()
            if self.cfg.transition_trace:
                self.metrics[:, 1] = (self.torque / self.limits).abs().mean(-1)
                expected = self._foot_phase() < self.commands[:, 8:9]
                self.metrics[:, 2] = (self.foot_contacts() != expected).float().mean(-1)
                self.replay_metrics = self.metrics.clone()
                self.replay_fixed_power_costs = torch.cat((tracking_terms * self.step_dt,
                    power[:, None] * self.step_dt, stability[:, None] * self.step_dt, fall_cost[:, None]), dim=-1)
            return self.step_dt * reward - fall_cost
        track = torch.exp(-error.square().sum(-1) / .25)
        if self.cfg.selector_reward in ("balanced", "physical"):
            # Require useful linear tracking without mistaking normal periodic
            # body-yaw oscillations for a world-heading drift.
            track = torch.exp(-error[:, :2].square().sum(-1) / .04 - error[:,2].square() / .25)
        speed = self.commands[:, :2].norm(dim=-1)
        dq = data.joint_vel.torch[:, self.joints]
        if self.cfg.selector_reward in ("balanced", "physical"):
            # Positive mechanical work; no uncalibrated motor resistance term.
            power = (self.torque * dq).clamp_min(0.).sum(-1)
        else:
            power = (self.torque * dq + .3 * self.torque.square()).clamp_min(0.).sum(-1)
        cot = torch.where(speed > .05, power / (self.mass * 9.81 * speed.clamp_min(.05)), 0.)
        saturation = (self.torque / self.limits).abs().amax(-1)
        contacts = self.foot_contacts()
        contact_error = (contacts != (self._foot_phase() < self.commands[:, 8:9])).float().mean(-1)
        energy = self._body_energy()
        delta = energy - self.energy
        self.energy.copy_(energy)
        work = (delta[:, 0] - delta[:, 1]).abs()
        self.metrics.copy_(torch.stack((cot, saturation, contact_error, work), dim=-1))
        if self.cfg.transition_trace:
            self.replay_metrics = self.metrics.clone()
        metric_reward = (1 - torch.tanh(self.metrics.square())).mean(-1)
        healthy = (-data.projected_gravity_b.torch[:, 2] > .7).float()
        heading = torch.exp(-self.replay_heading_error.square() / .09)
        if self.cfg.selector_reward == "physical":
            # These terms use measured motion and effort for every action.
            # A linear error retains a tracking signal even far from the command.
            tracking_cost = 9. * error[:, 0].abs() + 1.5 * error[:, 1].abs() + .30 * error[:, 2].abs()
            effort_cost = .13 * cot.clamp(max=8.) + .2 * saturation.square()
            tilt = data.projected_gravity_b.torch[:, :2].square().sum(-1)
            stability_cost = (tilt + .08 * angular[:, :2].square().sum(-1)
                              + .20 * linear[:, 2].square() + .10 * contact_error)
            still_command = (speed < .05) & (self.commands[:, 2].abs() < .08)
            support_score = .55 * contacts.float().mean(-1) * torch.exp(-25. * measured.square().sum(-1))
            still_cost = .04 * power / (self.mass * 9.81)
            posture_reward = torch.where(still_command, support_score - still_cost, 0.)
            reward = healthy * (3.2 + .12 * heading + posture_reward) - tracking_cost - effort_cost - stability_cost
            return self.step_dt * reward - 5. * self.reset_terminated.float()
        if self.cfg.selector_reward == "balanced":
            # Rational costs retain sensitivity at high CoT, unlike tanh(CoT^2).
            cost = (.7 * cot / (2 + cot) + .2 * saturation.square() + .2 * contact_error
                    + .2 * work / (.1 + work))
            tilt = data.projected_gravity_b.torch[:, :2].square().sum(-1)
            stability = 1.5 * tilt + .2 * angular[:, :2].square().sum(-1) + .3 * linear[:, 2].square()
            stand_reward = 0.
            if self.stand_control is not None:
                still = (speed < .05) & (self.commands[:, 2].abs() < .08)
                stationary = torch.exp(-20. * measured.square().sum(-1))
                stand_reward = self.stand_control.weight * torch.where(
                    still, .5 * stationary * contacts.float().mean(-1), -.8)
                # Turning in place still requires locomotion.
                track = torch.exp(-error[:, :2].square().sum(-1) / .04 - error[:,2].square() / .09)
            return self.step_dt * (healthy * (3 * track + .5 * heading + stand_reward) - cost - stability) - 5 * self.reset_terminated.float()
        return self.step_dt * healthy * (2 * track + metric_reward + .5 * heading) - 5 * self.reset_terminated.float()

    def _update_paper_metrics(self, contacts, desired_contacts):
        """Evaluate the four metrics before Isaac Lab resets a robot."""
        command = self.commands[:, :3]
        command_speed = command.norm(dim=-1)
        stopped = (command == 0.).all(dim=-1)
        joint_velocity = self.robot.data.joint_vel.torch[:, self.joints]
        power = (self.torque * joint_velocity + .3 * self.torque.square()).clamp_min(0.).sum(-1)
        cot_denominator = self.mass * 9.81 * command_speed.masked_fill(stopped, 1.)
        cot = (power / cot_denominator).masked_fill(stopped, 0.)
        saturation = (self.torque / self.limits).abs().mean(-1)
        contact_error = (contacts != desired_contacts).float().mean(-1)
        work = self._paper_cycle_work()
        self.metrics.copy_(torch.stack((cot, saturation, contact_error, work), dim=-1))
        if self.cfg.transition_trace:
            self.replay_metrics = self.metrics.clone()
        return cot, stopped

    def _paper_reward(self, velocity_error):
        """Full gait selection objective, equations (7) and (10)–(15)."""
        command = self.commands[:, :3]
        cot, stopped = self._update_paper_metrics(
            self.foot_contacts(), self._foot_phase() < self.commands[:, 8:9])

        stand_mismatch = (self.paper_action == self.stand_index) != stopped
        if self.v8_curriculum and not self.cfg.enable_stand:
            stand_mismatch = torch.zeros_like(stopped)
        smoothness = paper_psi(self.metrics.sum(-1)) * self.paper_switched
        if self.v9_fixed_reward:
            quality = paper_psi(self.metrics)
            forward_quality = torch.exp(-(
                velocity_error[:, 0] / V9_FLAT_REWARD["forward_tracking_scale_m_s"]
            ).square())
            lateral_quality = paper_psi(
                velocity_error[:, 1] / V9_FLAT_REWARD["lateral_tracking_scale_m_s"]
            )
            yaw_quality = paper_psi(
                velocity_error[:, 2] / V9_FLAT_REWARD["yaw_tracking_scale_rad_s"]
            )
            cot_quality = paper_psi(cot / V9_FLAT_REWARD["cot_scale"])
            reward = (
                V9_FLAT_REWARD["forward_tracking_weight"] * forward_quality
                + V9_FLAT_REWARD["lateral_tracking_weight"] * lateral_quality
                + V9_FLAT_REWARD["yaw_tracking_weight"] * yaw_quality
                + V9_FLAT_REWARD["cot_weight"] * cot_quality
                + V9_FLAT_REWARD["torque_saturation_weight"] * quality[:, 1]
                + V9_FLAT_REWARD["contact_phase_weight"] * quality[:, 2]
                + V9_FLAT_REWARD["external_work_weight"] * quality[:, 3]
                - V9_FLAT_REWARD["stand_mismatch_penalty"] * stand_mismatch
                - V9_FLAT_REWARD["switch_weight"] * smoothness
            )
            return reward
        if self.uses_axis_tracking:
            tracking_quality = paper_psi(velocity_error / self.tracking_scales)
            tracking = tracking_quality * self.tracking_weights
            cot_quality = paper_psi(cot / PAPER_V3["cot_scale"])
            cot_reward = PAPER_V3["cot_weight"] * cot_quality
            gait_reward = paper_psi(self.metrics[:, 1:])
            stand_penalty = -4. * stand_mismatch
            switch_penalty = -.4 * smoothness
            if self.fixed_metric_reward:
                cot_reward = FIXED_METRICS["cot_weight"] * cot_quality
                gait_reward *= self.torque_contact_work_weights
                forward_penalty = -FIXED_METRICS["forward_error_weight"] * velocity_error[:, 0].abs()
                fall_penalty = -FIXED_METRICS["fall_penalty"] * self.reset_terminated
                if self.cfg.transition_trace:
                    self.replay_reward_terms = torch.cat((tracking, cot_reward[:, None], gait_reward, torch.stack(
                        (stand_penalty, switch_penalty, forward_penalty, fall_penalty), dim=-1)), dim=-1)
                return (tracking.sum(-1) + cot_reward + gait_reward.sum(-1) + stand_penalty + switch_penalty
                        + forward_penalty + fall_penalty)
            if self.speed_weighted_reward:
                forward_speed = command[:, 0]
                low_speed, high_speed = PAPER_V4["transition_speed_m_s"]
                blend = ((forward_speed.abs() - low_speed) / (high_speed - low_speed)).clamp(0., 1.)
                blend = blend.square() * (3. - 2. * blend)
                forward_low, forward_high = PAPER_V4["forward_tracking_weights"]
                cot_low, cot_high = PAPER_V4["cot_weights"]
                tracking[:, 0] = tracking_quality[:, 0] * (forward_low + (forward_high - forward_low) * blend)
                cot_reward = cot_quality * (cot_low + (cot_high - cot_low) * blend)
                gait_reward *= self.torque_contact_work_weights
                shortfall = (-velocity_error[:, 0] * forward_speed.sign()).clamp(0., 1.)
                underspeed_penalty = -PAPER_V4["high_speed_shortfall_weight"] * blend * shortfall
                fall_penalty = -PAPER_V4["fall_penalty"] * self.reset_terminated
                if self.cfg.transition_trace:
                    self.replay_reward_terms = torch.cat((tracking, cot_reward[:, None], gait_reward, torch.stack(
                        (stand_penalty, switch_penalty, underspeed_penalty, fall_penalty), dim=-1)), dim=-1)
                return (tracking.sum(-1) + cot_reward + gait_reward.sum(-1) + stand_penalty + switch_penalty
                        + underspeed_penalty + fall_penalty)
            if self.cfg.transition_trace:
                self.replay_reward_terms = torch.cat((tracking, cot_reward[:, None], gait_reward,
                    stand_penalty[:, None], switch_penalty[:, None]), dim=-1)
            return tracking.sum(-1) + (cot_reward + gait_reward.sum(-1)) - .4 * (10. * stand_mismatch + smoothness)
        tracking = paper_psi(velocity_error.square().sum(-1))
        reward = .4 * (tracking - 10. * stand_mismatch - smoothness) + paper_psi(self.metrics).sum(-1)
        if self.paper_contact_weight or self.paper_low_speed_tracking_weight:
            cost = self.paper_contact_weight * self.metrics[:, 2]
            if self.paper_low_speed_tracking_weight:
                cost += self.paper_low_speed_tracking_weight * v8_selector.low_speed_forward_loss(velocity_error[:, 0])
            if self.cfg.enable_stand:
                cost.masked_fill_(self.paper_action == self.stand_index, 0.)
            reward -= v8_selector.low_speed_reward_window(command[:, 0]) * cost
        if self.paper_stand_handoff is not None:
            # The forced Trot bridge has no locomotion credit. Keep the Stand mismatch term.
            reward = torch.where(self.paper_stand_handoff, -4. * stand_mismatch, reward)
        return reward

    def _paper_cycle_work(self):
        from isaaclab.utils.math import quat_apply_inverse

        data = self.robot.data
        # Use base motion for the paper's kinetic terms, including rotation.
        angular = quat_apply_inverse(data.root_com_quat_w.torch, data.root_com_ang_vel_w.torch)
        translational = self.mass * data.root_com_lin_vel_b.torch.square().sum(-1)
        rotational = (angular * (self.base_inertia @ angular[..., None]).squeeze(-1)).sum(-1)
        kinetic = .5 * (translational + rotational)
        potential = self.mass * 9.81 * data.root_com_pos_w.torch[:, 2]
        energy_difference = kinetic - potential
        frequency = self.commands[:, 4] if self.phase_frequency is None else self.phase_frequency
        length = self.work_history.shape[1]
        cycle_steps = (self.step_dt * frequency).reciprocal().round().long().clamp(1, length - 1)
        # The signed sum of per-step energy changes telescopes over one cycle.
        # At reset, the episode-local index limits the window to fresh samples.
        age = self.control_steps - 1
        self.work_history.scatter_(1, age.remainder(length)[:, None], energy_difference[:, None])
        start = (age - cycle_steps).clamp_min(0).remainder(length)
        return energy_difference - self.work_history.gather(1, start[:, None]).squeeze(-1)

    def foot_contacts(self):
        return self.foot_forces()[..., 2].abs() > 1.

    def _reset_idx(self, ids):
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        if self.randomize_commands and self.cfg.terrain_profile == "challenging":
            travel = (self.robot.data.root_pos_w.torch[ids,:2] - self.terrain.env_origins[ids,:2]).norm(dim=-1)
            mature = self.control_steps[ids] >= 100
            up = mature & (travel > 4.5) & ~self.reset_terminated[ids]
            down = mature & self.reset_terminated[ids]
            self.terrain.update_env_origins(ids, up, down)
        super()._reset_idx(ids)
        self.commands[ids] = self.start_commands
        if self.scheduled_foot_offsets is not None:
            from gait_transition import wtw_offsets
            self.scheduled_foot_offsets[ids] = wtw_offsets(self.commands[ids,4:9])
            self.phase_frequency[ids] = self.commands[ids,4]
        self.metrics[ids] = 0.
        self.energy[ids, 0] = 0.
        self.energy[ids, 1] = 9.81 * (self.terrain.env_origins[ids, 2] + self.cfg.robot.init_state.pos[2])
        self.command_rate[ids] = 0.
        if self.paper_commands:
            self.commands[ids, :3] = 0.
        if self.randomize_commands:
            self.sample_commands(ids)
        if self.stand_control is not None:
            self.stand_control.reset(ids, self.commands)
            if self.cfg.start_standing:
                self.stand_control.start_standing(ids)

    def sample_commands(self, ids):
        old = self.commands[ids, :3]
        if self.v9_fixed_reward:
            at_reset = self.control_steps[ids] == 0
            old = torch.where(at_reset[:, None], 0., old)
            random = torch.rand(len(ids), 5, device=self.device)
            forward = 2. * random[:, 0]
            lateral = .12 * random[:, 1] - .06
            yaw = .24 * random[:, 2] - .12
            destination = torch.stack((forward, lateral, yaw), dim=-1)
            if self.cfg.enable_stand:
                destination[random[:, 3] < V9_COMMAND_SAMPLING["zero_command_probability"]] = 0.
            seconds = .5 * random[:, 4]
            self.set_command_ramp(ids, old, destination, seconds)
            return
        if self.v8_curriculum:
            at_reset = self.control_steps[ids] == 0
            old = torch.where(at_reset[:, None], 0., old)
            random = torch.rand(len(ids), 7, device=self.device)
            destination, seconds, hold = v8_selector.sample_targets(
                old, self.sample_forward(random[:, 5]), at_reset, random[:, :5])
            if self.cfg.enable_stand:
                stop = ~hold & (destination[:, 0] <= 1.1) & (random[:, 6] < v8_selector.STAND_LOW_TARGET_STOP_PROBABILITY)
                destination[stop] = 0.
            self.set_command_ramp(ids, old, destination, seconds)
            kick = (random[:, 6] < v8_selector.CURRICULUM["lateral_kick_probability_on_hold"]) & hold
            kick_ids = ids[kick]
            if len(kick_ids):
                lo, hi = v8_selector.CURRICULUM["lateral_kick_m_s"]
                magnitude = lo + (hi - lo) * torch.rand(len(kick_ids), device=self.device)
                signed = torch.where(torch.rand_like(magnitude) < .5, -magnitude, magnitude)
                data = self.robot.data
                velocity = torch.cat((data.root_lin_vel_w.torch[kick_ids],
                                      data.root_ang_vel_w.torch[kick_ids]), dim=-1)
                velocity[:, 1] += signed
                self.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=kick_ids)
            return
        values = torch.rand(len(ids), 3, device=self.device)
        if self.paper_commands:
            forward = 1.5 * values[:, 0] if self.vx_bins is None else self.sample_forward(values[:, 0])
            command = torch.stack((forward, torch.zeros_like(forward), 2. * values[:, 1] - 1.), dim=-1)
            if self.cfg.enable_stand:
                command[torch.rand(len(ids), device=self.device) < .2] = 0.
            self.set_command_ramp(ids, old, command, values[:, 2] * .5)
            return
        # Default range for selector objectives without speed bins.
        command = values * self.commands.new_tensor([.7, .2, .4]) + self.commands.new_tensor([.5, -.1, -.2])
        if self.vx_bins is not None:
            command[:, 0] = self.sample_forward(values[:, 0])
        if self.cfg.enable_stand:
            draw = torch.rand(len(ids), device=self.device)
            # Include stops and turning in place in addition to forward locomotion.
            command[draw < .20] = 0.
            turning = (.20 <= draw) & (draw < .30)
            command[turning, :2] = 0.
            turn = values[turning, 2]
            command[turning, 2] = torch.where(turn < .5, -.20, .20)
        self.commands[ids, :3] = command
        self.command_rate[ids] = command - old

    def sample_forward(self, fraction):
        draw = torch.rand_like(fraction)
        interval = (((len(self.vx_bins) - 1) * draw).long() if self.vx_bin_cdf is None
                    else torch.bucketize(draw, self.vx_bin_cdf))
        return torch.lerp(self.vx_bins[interval], self.vx_bins[interval + 1], fraction)

    def set_command_ramp(self, ids, old, target, seconds):
        ticks = (seconds / self.step_dt).round().long()
        self.command_target[ids] = target
        self.command_ticks_left[ids] = ticks
        self.command_increment[ids] = (target - old) / ticks.clamp_min(1)[:, None]
        current = torch.where(ticks[:, None] == 0, target, old)
        self.commands[ids, :3] = current
        self.command_rate[ids] = current - old

    def advance_command_ramp(self, reset):
        current = self.commands[:, :3]
        ticks = self.command_ticks_left
        updated = torch.where(ticks[:, None] == 1, self.command_target, current + self.command_increment)
        moving = (ticks > 0) & ~reset
        self.command_rate.copy_(torch.where(moving[:, None], updated - current, 0.))
        current.add_(self.command_rate)
        ticks.sub_(moving.long())

    def _get_observations(self):
        if getattr(self, "v8_curriculum", False):
            # Isaac Lab calls this before the next scheduler command is ready.
            # The wrapper samples the history when the frozen actor runs.
            return self._locomotion_observation(snapshot=not self.v8_weighted)
        return super()._get_observations()

    def observe_locomotion(self):
        return super()._get_observations()


class GaitSelectorEnv(RslRlVecEnvWrapper):
    """Apply gait decisions while keeping the frozen locomotion actor at 50 Hz."""

    def __init__(self, env, low_policy, initial_gait, hold_steps=10, paper_observation=False,
                 mask_transitions=False, dwell_cycles=0., rule_pd_stand=False, cooldown_seconds=0.):
        self.low_policy = low_policy
        self.low_action = torch.zeros_like(env.actions)
        self.hold_steps = hold_steps
        self.initial_gait = initial_gait
        self.gait_table = env.commands.new_tensor(list(env.gait_profiles.values()))
        self.action_names = (*env.gait_profiles, "stand") if env.cfg.enable_stand else tuple(env.gait_profiles)
        self.rule_pd_stand = rule_pd_stand
        if env.cfg.enable_stand or rule_pd_stand:
            from stand_control import StandControl
            env.stand_control = StandControl(env.commands)
        self.gait = torch.full((env.num_envs,), initial_gait, device=env.device, dtype=torch.long)
        self.last_falls = torch.zeros_like(self.gait, dtype=torch.bool)
        self.frame_callback = None
        self.trace_callback = None
        self.paper_observation = None
        self.mask_transitions = mask_transitions
        self.log_fast_gaits = False
        self.low_step_count = 0
        self.cooldown_steps = round(cooldown_seconds / env.step_dt)
        self.cooldown_until = torch.zeros_like(self.gait) if self.cooldown_steps else None
        self.last_state = env.commands.new_zeros(env.num_envs, 5)
        self.last_upright = env.commands.new_ones(env.num_envs)
        self.last_heading_error = env.commands.new_zeros(env.num_envs)
        self.last_min_height = env.commands.new_zeros(env.num_envs)
        self.transition_start = env.commands[:, 4:9].clone()
        self.transition_elapsed = env.commands.new_full((env.num_envs,), env.cfg.selector_transition_s)
        self.transition_source = self.gait.clone()
        if env.v8_weighted:
            self.preferred_gaits = env.commands.new_tensor(
                [(name == "trotting", name == "running") for name in self.action_names])
        self.dwell_until = None
        if dwell_cycles:
            self.dwell_until = torch.zeros_like(self.gait)
            self.dwell_steps = (dwell_cycles / (self.gait_table[:, 0] * env.step_dt)).round().long()
            self.recovery_choices = torch.tensor(
                [name in ("pronking", "limping") for name in self.action_names], device=env.device)
        self.scheduler = None
        if env.cfg.transition_method != "fixed":
            from gait_transition import GaitTransition
            self.scheduler = GaitTransition(env.commands[:,4:9], env.step_dt, env.cfg.transition_method,
                env.cfg.transition_leg_length, env.cfg.transition_max_speed, env.cfg.robot.init_state.pos[2])
            env.phase_frequency = self.scheduler.clock_frequency
            env.scheduled_foot_offsets = self.scheduler.foot_offsets
        super().__init__(env)
        self.num_actions = 1
        if paper_observation:
            from learning_to_adapt_selector import LearningToAdaptObservation

            self.paper_observation = LearningToAdaptObservation(self)
            self.paper_observation.reset()
        if env.uses_paper_reward:
            env.paper_action.copy_(self.target_gait())

    def reset(self):
        _, info = self.env.reset()
        self.low_action.zero_()
        self.gait.fill_(self.initial_gait)
        self.last_falls.zero_()
        self.transition_start.copy_(self.env.commands[:, 4:9])
        self.transition_elapsed.fill_(self.env.cfg.selector_transition_s)
        self.transition_source.fill_(self.initial_gait)
        if self.dwell_until is not None:
            self.dwell_until.zero_()
        if self.cooldown_until is not None:
            self.cooldown_until.zero_()
        if self.scheduler is not None:
            self.scheduler.reset(slice(None), self.env.commands[:,4:9])
        if self.env.uses_paper_reward:
            self.env.paper_action.copy_(self.target_gait())
        if self.paper_observation is not None:
            self.paper_observation.reset()
        return self.get_observations(), info

    def _step_locomotion(self):
        env = self.env
        if env.common_step_counter % env.cfg.locomotion_stride == 0:
            self.low_action.copy_(self.low_policy(env.observe_locomotion()))
        _, reward, terminated, truncated, _ = env.step(self.low_action)
        if env.cfg.locomotion_stride > 1:
            self.low_action.masked_fill_((terminated | truncated)[:, None], 0.)
        if env.ramped_commands:
            env.advance_command_ramp(terminated | truncated)
        return reward, terminated, truncated

    def get_observations(self):
        if self.paper_observation is not None:
            observations = {"policy": self.paper_observation.observe()}
            if self.mask_transitions:
                observations["gait_mask"] = self._valid_gaits()
            return TensorDict(observations, batch_size=[self.num_envs])
        env = self.env
        data = env.robot.data
        q = data.root_quat_w.torch
        yaw = torch.atan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1].square()+q[:,2].square()))
        heading_error = (yaw-env.heading_target+torch.pi).remainder(2*torch.pi)-torch.pi
        state = torch.cat((
            data.root_lin_vel_b.torch, data.root_ang_vel_b.torch, data.projected_gravity_b.torch,
            env.commands[:, :3], heading_error[:, None], env.command_rate,
            (env.body_clearance()[:,None] if env.cfg.terrain_profile == "challenging" else
             data.root_pos_w.torch[:, 2:3] - env.terrain.env_origins[:, 2:3]),
            env.foot_contacts().float(), env.torque / env.limits,
            (2 * torch.pi * env.phase[:, None]).sin(), (2 * torch.pi * env.phase[:, None]).cos(),
            nn.functional.one_hot(self.target_gait(), len(self.action_names)).float(), env.metrics,
        ), dim=-1).clamp(-10., 10.)
        if self.scheduler is not None or env.cfg.selector_transition_s > .100001:
            progress = (self.scheduler.progress if self._scheduler_active() else
                        (self.transition_elapsed / env.cfg.selector_transition_s).clamp(0,1))
            state = torch.cat((state, env.commands[:, 4:9],
                progress[:, None],
                (env.control_steps * env.step_dt / 1.2).clamp(0, 1)[:, None]), dim=-1)
        if env.stand_control is not None:
            state = torch.cat((state, env.stand_control.weight[:, None]), dim=-1)
        observations = {"policy": state}
        if self.mask_transitions:
            observations["gait_mask"] = self._valid_gaits()
        return TensorDict(observations, batch_size=[self.num_envs])

    def _valid_gaits(self):
        current = self.gait if self.rule_pd_stand else self.target_gait()
        keep = nn.functional.one_hot(current, len(self.action_names)).bool()
        available = self._gait_change_ready(self._scheduler_active())[:, None]
        if self.rule_pd_stand:
            available = available & ~self._rule_controls_gait()[:, None]
        if self.env.paper_stand_handoff is not None:
            available = available & self.env.stand_control.settled[:, None]
        if self.dwell_until is not None:
            data = self.env.robot.data
            tipped = -data.projected_gravity_b.torch[:, 2] < math.cos(math.radians(10.))
            fast_rotation = data.root_ang_vel_b.torch[:, :2].square().sum(-1) > 2.**2
            recovery = (tipped | fast_rotation) & ~self.recovery_choices[self.gait]
            available = available & ((self.low_step_count >= self.dwell_until)[:, None]
                                     | (recovery[:, None] & self.recovery_choices))
        if self.cooldown_until is not None:
            available = available & (self.low_step_count >= self.cooldown_until)[:, None]
        return available | keep

    def target_gait(self):
        stand = self.env.stand_control
        return self.gait if stand is None else torch.where(stand.requested, self.env.stand_index, self.gait)

    def active_gait(self):
        stand = self.env.stand_control
        return self.gait if stand is None else torch.where(stand.weight >= 1., self.env.stand_index, self.gait)

    def _scheduler_active(self):
        return self.scheduler is not None and self.low_step_count*self.env.step_dt >= self.env.cfg.transition_warmup_s-1e-6

    def _gait_change_ready(self, scheduled):
        ready = self.scheduler.ready if scheduled else self.transition_elapsed >= self.env.cfg.selector_transition_s - 1e-6
        if self.env.cfg.startup_mode == "blend":
            ready &= self.env.control_steps >= round(1.2 / self.env.step_dt)
        return ready

    def _wants_rule_stand(self):
        env = self.env
        command = env.command_target if env.ramped_commands else env.commands[:, :3]
        return (command == 0.).all(dim=-1)

    def _rule_controls_gait(self):
        stand = self.env.stand_control
        return self._wants_rule_stand() | stand.requested | (stand.progress > 0.)

    @torch.no_grad()
    def step(self, actions):
        env = self.env
        requested = actions.reshape(-1).long()
        rule_stand = self._rule_controls_gait() if self.rule_pd_stand else None
        v8_command = env.commands[:, 0].clone() if env.v8_curriculum and env.randomize_commands else None
        selectable_stand = env.paper_stand_handoff is not None
        track_stand = env.cfg.enable_stand and (env.stand_mismatch_weight or self.log_fast_gaits or selectable_stand)
        if track_stand:
            stopped = (env.commands[:, :3] == 0.).all(dim=-1)
            wants_stand = requested == env.stand_index
        if selectable_stand:
            settled_before = env.stand_control.settled
        if self.paper_observation is not None:
            self.paper_observation.record(requested, rule_stand)
        if env.uses_paper_reward:
            # Equation (15) uses the selector's output, including requests
            # temporarily held by the scheduler or bridged through Trot.
            previous = env.paper_action
            if rule_stand is not None:
                previous = torch.where(previous == env.stand_index, self.gait, previous)
            env.paper_switched.copy_(requested != previous)
            env.paper_action.copy_(requested)
            if rule_stand is not None:
                env.paper_switched.masked_fill_(rule_stand, False)
                env.paper_action.masked_fill_(rule_stand, env.stand_index)
        if self.scheduler is not None or env.cfg.selector_transition_s > .100001:
            obs, reward, done, info = self._step_smooth(requested, rule_stand)
        else:
            obs, reward, done, info = self._step_fixed(requested)
        if rule_stand is not None:
            reward.masked_fill_(rule_stand, 0.)
            info["rule_stand"] = rule_stand
            info["log"]["Stand/rule_control_fraction"] = rule_stand.float().mean()
        if v8_command is not None:
            log = info["log"]
            for label, mask in (("low", v8_command <= 1.1), ("high", v8_command >= 1.8)):
                if rule_stand is not None:
                    mask = mask & ~rule_stand
                if selectable_stand:
                    mask = mask & settled_before & ~stopped
                count = mask.sum().clamp_min(1)
                log[f"V8/{label}_exposure"] = mask.float().mean()
                for gait in ("trotting", "running"):
                    index = self.action_names.index(gait)
                    log[f"V8/{label}_{gait}_requests"] = (mask & (requested == index)).sum() / count
                if label == "low" and env.paper_contact_weight:
                    log["V8/low_contact_error"] = (mask * env.metrics[:, 2]).sum() / count
                if label == "low" and env.paper_low_speed_tracking_weight:
                    squared_error = (self.last_state[:, 0] - v8_command).square()
                    log["V8/low_forward_rmse"] = ((mask * squared_error).sum() / count).sqrt()
            if env.v8_reward_settings is not None:
                for name, value in env.v8_terms.items():
                    log[f"V8/{name}_last_tick"] = value.mean()
            if env.transition_reward_paused is not None:
                log["V8/transition_reward_paused"] = env.transition_reward_paused.float().mean()
        if env.uses_paper_reward:
            env.paper_action.copy_(torch.where(done.bool(), self.target_gait(), env.paper_action))
            reward /= self.hold_steps
            if env.v8_curriculum:
                reward *= env.step_dt
        if track_stand:
            mismatch = wants_stand != stopped
            if env.stand_mismatch_weight:
                reward -= env.stand_mismatch_weight * (self.hold_steps * env.step_dt) * mismatch.float()
            if self.log_fast_gaits:
                standing = self.active_gait() == env.stand_index
                info["log"].update({"Stand/zero_exposure": stopped.float().mean(),
                    "Stand/zero_requested": (stopped & wants_stand).float().mean(),
                    "Stand/zero_executed": (stopped & standing).float().mean(),
                    "Stand/moving_requested": (~stopped & wants_stand).float().mean(),
                    "Stand/moving_executed": (~stopped & standing).float().mean()})
            if selectable_stand:
                stand_log = info["log"]
                zero_ready = stopped & settled_before
                moving_ready = ~stopped & settled_before
                stand_log["Stand/zero_velocity_exposure"] = stopped.float().mean()
                stand_log["Stand/choice_at_zero"] = (zero_ready & wants_stand).sum() / zero_ready.sum().clamp_min(1)
                stand_log["Stand/choice_while_moving"] = (moving_ready & wants_stand).sum() / moving_ready.sum().clamp_min(1)
                stand_log["Stand/physical_pd_fraction"] = (env.stand_control.weight >= 1.).float().mean()
        return obs, reward, done, info

    def _step_fixed(self, requested):
        env = self.env
        changed = requested != self.gait
        start = env.commands[:, 4:9].clone()
        target = self.gait_table[requested]
        cumulative = torch.zeros(self.num_envs, device=self.device)
        done = torch.zeros_like(self.last_falls)
        timeouts = torch.zeros_like(done)
        self.last_falls.zero_()
        self.last_min_height.fill_(float("inf"))
        delta = target - start
        delta[:, 1:4] = (delta[:, 1:4] + .5).remainder(1.) - .5

        for index in range(self.hold_steps):
            # Keep phase continuous and feed intermediate gait commands to the frozen low-level policy.
            blend = min(1., (index + 1) / min(5, self.hold_steps))
            gait_commands = start + blend * delta
            gait_commands[:, 1:4] = gait_commands[:, 1:4].remainder(1.)
            env.commands[:, 4:9] = torch.where(done[:, None], self.gait_table[self.initial_gait], gait_commands)
            reward, terminated, truncated = self._step_locomotion()
            cumulative += torch.where(done, 0., reward)
            height = (env.body_clearance() if env.cfg.terrain_profile == "challenging" else
                      env.replay_state[:,3] - env.terrain.env_origins[:,2])
            self.last_min_height.copy_(torch.where(done, self.last_min_height,
                                                  torch.minimum(self.last_min_height, height)))
            self.last_state.copy_(torch.where(done[:, None], self.last_state, env.replay_state))
            self.last_upright.copy_(torch.where(done, self.last_upright, env.replay_upright))
            self.last_heading_error.copy_(torch.where(done, self.last_heading_error, env.replay_heading_error))
            self.last_falls |= ~done & terminated
            timeouts |= ~done & truncated & ~terminated
            done |= terminated | truncated
            self.low_step_count += 1
            if self.frame_callback is not None and self.low_step_count % round(.04 / env.step_dt) == 0:
                self.frame_callback(self, requested)

        self.gait.copy_(torch.where(done, self.initial_gait, requested))
        env.commands[:, 4:9] = self.gait_table[self.gait]
        if env.randomize_commands:
            # Change commands only at selector boundaries, about every four seconds.
            interval = round(4 / env.step_dt)
            crossed = (env.episode_length_buf % interval < self.hold_steps) & ~done
            env.command_rate.zero_()
            env.sample_commands(crossed.nonzero().flatten())
        if not env.uses_paper_reward:
            switch_cost = (env.fixed_power_settings["switch_cost"] if env.cfg.selector_reward == "fixed-power-v8"
                           else .02)
            cumulative -= switch_cost * changed.float()
        info = {"time_outs": timeouts, "log": {"Selector/fall_rate": self.last_falls.float().mean()}}
        return self.get_observations(), cumulative, done.long(), info

    def _step_smooth(self, requested, rule_stand=None):
        env = self.env
        if self.log_fast_gaits:
            policy_request = requested
            fast_threshold = 1.2 if env.paper_commands and env.vx_bins is None else 1.8
            fast = env.commands[:, 0] >= fast_threshold
            trot_request = requested == self.action_names.index("trotting")
            run_index = self.action_names.index("running")
            run_request = requested == run_index
            run_entry = run_request & (self.active_gait() != run_index)
        scheduled = self._scheduler_active()
        duration = self.scheduler.duration if scheduled else env.cfg.selector_transition_s
        ready = self._gait_change_ready(scheduled)
        if self.dwell_until is not None or self.cooldown_until is not None:
            ready &= self._valid_gaits().gather(1, requested[:, None]).squeeze(1)
        stand = env.stand_control
        stand_changed = torch.zeros_like(ready)
        if stand is not None:
            want_stand = self._wants_rule_stand() if self.rule_pd_stand else requested == env.stand_index
            stand_changed = stand.request(want_stand, ready)
            # Trot is the bridge into and out of the standing controller.
            # A Stand request blocked during startup must still map to a
            # valid locomotion profile before the scheduler indexes its table.
            use_trot = want_stand | stand.requested | (stand.progress > 0.) | stand_changed
            requested = torch.where(use_trot, 0, requested)
        changed = (requested != self.gait) & ready
        if self.cooldown_until is not None:
            accepted_change = changed | stand_changed
            self.cooldown_until.copy_(torch.where(
                accepted_change,
                torch.full_like(self.cooldown_until, self.low_step_count + self.cooldown_steps),
                self.cooldown_until,
            ))
        policy_changed = changed if rule_stand is None else changed & ~rule_stand
        self.transition_source[changed] = self.gait[changed]
        self.transition_start[changed] = env.commands[changed, 4:9]
        self.transition_elapsed[changed] = 0.
        if scheduled:
            self.scheduler.begin(env.commands[:,4:9], self.gait_table[requested], changed,
                env.robot.data.root_lin_vel_b.torch[:,:2].norm(dim=-1), env.commands[:,:2].norm(dim=-1))
            env.scheduled_phase_enabled[changed] = True
        self.gait.copy_(torch.where(changed, requested, self.gait))
        delta = self.gait_table[self.gait] - self.transition_start
        delta[:, 1:4] = (delta[:, 1:4] + .5).remainder(1.) - .5
        cumulative = env.commands.new_zeros(env.num_envs)
        done = torch.zeros_like(self.last_falls)
        timeouts = torch.zeros_like(done)
        self.last_falls.zero_()
        self.last_min_height.fill_(float("inf"))
        for index in range(self.hold_steps):
            if env.transition_reward_paused is not None:
                # Include the tick that completes the transition.
                env.transition_reward_paused.copy_(~self.scheduler.ready if scheduled
                    else self.transition_elapsed < duration - 1e-6)
            if scheduled:
                if self.dwell_until is not None:
                    was_transitioning = ~self.scheduler.ready
                profile, _ = self.scheduler.advance()
                self.transition_elapsed.copy_(self.scheduler.elapsed)
                progress = self.scheduler.progress
            else:
                self.transition_elapsed.add_(env.step_dt).clamp_(max=duration)
                progress = (self.transition_elapsed / duration).clamp(0, 1)
                blend = progress.square() * (3 - 2 * progress)
                profile = self.transition_start + blend[:, None] * delta
                profile[:, 1:4] = profile[:, 1:4].remainder(1.)
            env.commands[:, 4:9] = torch.where(done[:, None], self.gait_table[self.initial_gait], profile)
            if env.v8_weighted:
                env.preference_mix.copy_(torch.lerp(self.preferred_gaits[self.transition_source],
                    self.preferred_gaits[self.gait], progress[:, None]))
                env.accepted_switch.copy_(changed if index == 0 else torch.zeros_like(changed))
            if self.scheduler is not None and not scheduled:
                # Identical fixed-controller warm-up for matched-entry tests.
                # Preserve the actual WTW phase during this warm-up; canonical
                # leg offsets are equivalent modulo one cycle at each frame.
                self.scheduler.reset(slice(None),env.commands[:,4:9])
            if stand is not None:
                if env.paper_stand_handoff is not None:
                    env.paper_stand_handoff.copy_(~stand.settled | stand_changed)
                stand.advance(env.commands[:, :3], env.step_dt)
            age = env.control_steps.clone() if self.trace_callback is not None else None
            command = env.commands[:,:3].clone() if self.trace_callback is not None else None
            reward, terminated, truncated = self._step_locomotion()
            if self.trace_callback is not None:
                self.trace_callback(self, ~done, terminated, truncated,
                    policy_changed if index == 0 else torch.zeros_like(changed), profile, progress, duration, age, command)
            cumulative += torch.where(done, 0., reward)
            height = (env.body_clearance() if env.cfg.terrain_profile == "challenging" else
                      env.replay_state[:,3] - env.terrain.env_origins[:,2])
            self.last_min_height.copy_(torch.where(done, self.last_min_height,
                                                  torch.minimum(self.last_min_height, height)))
            self.last_state.copy_(torch.where(done[:, None], self.last_state, env.replay_state))
            self.last_upright.copy_(torch.where(done, self.last_upright, env.replay_upright))
            self.last_heading_error.copy_(torch.where(done, self.last_heading_error, env.replay_heading_error))
            self.last_falls |= ~done & terminated
            timeouts |= ~done & truncated & ~terminated
            finished = ~done & (terminated | truncated)
            done |= terminated | truncated
            if self.scheduler is not None:
                self.scheduler.reset(finished, self.gait_table[self.initial_gait].expand(int(finished.sum()),-1))
            if scheduled and self.dwell_until is not None:
                settled = was_transitioning & self.scheduler.ready & ~done
                self.dwell_until.copy_(torch.where(settled,
                    self.low_step_count + 1 + self.dwell_steps[self.gait], self.dwell_until))
            self.low_step_count += 1
            if self.paper_observation is not None:
                self.paper_observation.advance(terminated | truncated)
            if self.frame_callback is not None and self.low_step_count % round(.04 / env.step_dt) == 0:
                active = self.active_gait()
                if rule_stand is not None:
                    active = torch.where(rule_stand & (active != env.stand_index), env.stand_index + 1, active)
                self.frame_callback(self, active)
        self.gait[done] = self.initial_gait
        if self.dwell_until is not None:
            self.dwell_until.masked_fill_(done, 0)
        if self.cooldown_until is not None:
            self.cooldown_until.masked_fill_(done, 0)
        self.transition_start[done] = self.gait_table[self.initial_gait]
        self.transition_elapsed[done] = env.cfg.selector_transition_s
        if self.scheduler is not None:
            self.scheduler.reset(done, self.gait_table[self.initial_gait].expand(int(done.sum()),-1))
        env.commands[done, 4:9] = self.gait_table[self.initial_gait]
        if env.randomize_commands:
            command_interval = v8_selector.CURRICULUM["command_interval_s"] if env.v8_curriculum else 4.
            crossed = (env.episode_length_buf % round(command_interval / env.step_dt) < self.hold_steps) & ~done
            if not env.v8_curriculum:
                env.command_rate.zero_()
            env.sample_commands(crossed.nonzero().flatten())
        info = {"time_outs": timeouts, "log": {"Selector/fall_rate": self.last_falls.float().mean(),
                "Selector/switch_rate": policy_changed.float().mean(), "Selector/cot": env.metrics[:,0].mean(),
                "Selector/transition_fraction": ((~self.scheduler.ready).float().mean() if scheduled
                    else (self.transition_elapsed < duration).float().mean())}}
        for index, name in enumerate(env.gait_profiles):
            selected = self.gait == index
            if rule_stand is not None:
                selected = selected & ~rule_stand
            if env.paper_stand_handoff is not None:
                selected = selected & ~env.paper_stand_handoff & ~stand.requested
            info["log"]["Selector/gait_" + name] = selected.float().mean()
        if self.dwell_until is not None:
            info["log"]["Selector/dwell_fraction"] = (self.low_step_count < self.dwell_until).float().mean()
        if stand is not None:
            info["log"]["Selector/gait_stand"] = (stand.weight >= 1.).float().mean()
            info["log"]["Selector/stand_requested"] = stand.requested.float().mean()
            info["log"]["Selector/still_command"] = ((env.commands[:, :2].norm(dim=-1)<.05) &
                (env.commands[:, 2].abs()<.08)).float().mean()
        if env.cfg.terrain_profile in ("challenging", "paper-fractal") and hasattr(env.terrain, "terrain_levels"):
            info["log"]["Selector/terrain_level"] = env.terrain.terrain_levels.float().mean()
        if env.uses_axis_tracking and env.randomize_commands:
            forward = env.commands[:, 0]
            high_speed = HIGH_SPEED_CURRICULUM["vx_bins_m_s"][-2] if env.speed_weighted_reward else PAPER_V3["vx_bins_m_s"][-2]
            info["log"]["Selector/high_speed_command"] = (forward > high_speed).float().mean()
            info["log"]["Selector/max_forward_command"] = forward.max()
        if self.log_fast_gaits:
            run_accepted = changed & (requested == run_index)
            active = self.active_gait()
            # Rates share the same denominator. Divide by exposure to obtain
            # conditional proportions without bias from batches with no fast commands.
            info["log"].update({
                "Fast/exposure": fast.float().mean(),
                "Fast/trot_requests": (fast & trot_request).float().mean(),
                "Fast/run_requests": (fast & run_request).float().mean(),
                "Fast/run_executed": (fast & (active == run_index)).float().mean(),
                "Fast/run_entry_requests": (fast & run_entry).float().mean(),
                "Fast/run_entry_blocked": (fast & run_entry & ~run_accepted).float().mean(),
                "Fast/falls": (fast & self.last_falls).float().mean(),
            })
            for name in (gait for gait in RECOVERY_GAITS if gait in self.action_names):
                index = self.action_names.index(name)
                info["log"][f"Recovery/{name}_requests"] = (policy_request == index).float().mean()
                info["log"][f"Recovery/{name}_entries"] = (changed & (requested == index)).float().mean()
                info["log"][f"Recovery/{name}_active"] = (active == index).float().mean()
        if env.v8_reward_settings is not None:
            cumulative -= env.v8_reward_settings["accepted_switch_cost"] * changed.float()
        elif not env.uses_paper_reward:
            switch_cost = env.fixed_power_settings["switch_cost"] if env.fixed_power_settings is not None else .01
            cumulative -= switch_cost * (changed | stand_changed).float()
        return self.get_observations(), cumulative, done.long(), info


def play_selector(env, policy, steps, output, video_dir=None, vx_schedule=None, speed_segment_seconds=4.,
                  lateral_impulse=None):
    """Record selector telemetry before resets and optional 25 FPS video."""
    import csv
    import json
    import numpy as np
    from contextlib import nullcontext

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    names = (*env.action_names, "stand", "stand_transition") if env.rule_pd_stand else env.action_names
    counts = [0] * len(names)
    active_counts = [0] * len(names)
    falls = 0
    resets = 0
    timeouts = 0
    switches = 0
    rewards, samples, upright, heading_errors = [], [], [], []
    ages = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
    video = Path(video_dir) / "selector.mp4" if video_dir else None
    writer_context = nullcontext()
    if video:
        import imageio.v2 as imageio
        from PIL import Image, ImageDraw, ImageFont
        from isaacsim.core.rendering_manager import ViewportManager
        video.parent.mkdir(parents=True, exist_ok=True)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        writer_context = imageio.get_writer(str(video), fps=25, codec="libx264", quality=8, macro_block_size=2)

    trace_path = output.with_suffix(".steps.csv") if env.unwrapped.cfg.transition_trace else None
    trace_context = trace_path.open("w", newline="") if trace_path else nullcontext()
    with torch.no_grad(), output.open("w", newline="") as stream, writer_context as video_writer, trace_context as trace_stream:
        writer = csv.writer(stream)
        writer.writerow(("decision", "env", "selected_gait", "vx_cmd", "vx", "vy_cmd", "vy",
                         "yaw_cmd", "yaw_rate", "upright_cos", "heading_error", "reward", "terminated", "done",
                         "base_z", "cot", "torque_saturation", "contact_error", "work", "active_gait", "min_height"))
        obs, _ = env.reset()
        env.low_step_count = 0
        if trace_stream is not None:
            from transition_trace import TransitionTrace
            env.trace_callback = TransitionTrace(trace_stream)
        if video:
            for _ in range(8):
                env.unwrapped.render()

            def capture(wrapper, requested):
                base = wrapper.unwrapped
                position = base.robot.data.root_pos_w.torch[0].cpu().numpy()
                ViewportManager.set_camera_view("/OmniverseKit_Persp",
                    eye=(position + np.array([1.8, -2.4, 1.2])).tolist(),
                    target=(position + np.array([0., 0., -.05])).tolist())
                frame = base.render(recompute=False)
                if frame is None:
                    raise RuntimeError("Selector video camera returned no frame")
                picture = Image.fromarray(frame)
                draw = ImageDraw.Draw(picture)
                draw.rectangle((8, 8, 920, 124), fill=(20, 20, 20))
                gait = names[int(requested[0])]
                draw.text((20, 14), f"GAIT CONTROL | {base.cfg.transition_method.upper()} | {gait.upper()} | {base.cfg.terrain.terrain_type}", fill="white", font=font)
                draw.text((20, 40), f"t={wrapper.low_step_count * base.step_dt:.2f}s  vx cmd={base.commands[0,0]:.2f} actual={base.replay_state[0,0]:.2f} m/s", fill="white", font=font)
                draw.text((20, 66), f"yaw cmd={base.commands[0,2]:.2f} actual={base.replay_state[0,2]:.2f}  falls={falls} resets={resets}", fill=(150,240,170), font=font)
                draw.text((20, 92), f"World heading error={base.replay_heading_error[0]:.2f} rad", fill="white", font=font)
                video_writer.append_data(np.asarray(picture))
            env.frame_callback = capture
        try:
            for step in range(steps):
                base = env.unwrapped
                if lateral_impulse and step == round(lateral_impulse[0] / (env.hold_steps * base.step_dt)):
                    ids = torch.arange(env.num_envs, device=env.device)
                    data = base.robot.data
                    velocity = torch.cat((data.root_lin_vel_w.torch, data.root_ang_vel_w.torch), dim=-1)
                    velocity[:, 1] += (1 - 2 * (ids % 2)) * lateral_impulse[1]
                    base.robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
                    obs = env.get_observations()
                if vx_schedule:
                    elapsed = step * env.hold_steps * base.step_dt
                    segment = min(int((elapsed + 1e-9) / speed_segment_seconds), len(vx_schedule) - 1)
                    old_commands = base.commands[:, :3].clone()
                    # Reapply after resets, then rebuild the high-level observation
                    # so the selector sees this command and its change immediately.
                    base.commands[:, 0] = vx_schedule[segment]
                    base.command_rate.copy_(base.commands[:, :3] - old_commands)
                    obs = env.get_observations()
                action = policy(obs)
                if not torch.isfinite(action).all():
                    raise RuntimeError("Non-finite gait selector output")
                previous = env.target_gait().clone()
                obs, reward, done, info = env.step(action)
                if not (obs["policy"].isfinite().all() and reward.isfinite().all()):
                    raise RuntimeError("Non-finite gait selector observation or reward")
                state = env.last_state
                cmd = env.unwrapped.commands[:, :3].clone()
                if vx_schedule:
                    # Auto-reset can restore start_commands before telemetry is
                    # written; record the command used during this decision.
                    cmd[:, 0] = vx_schedule[segment]
                ages += 1
                valid = (ages > 5) & ~done.bool()
                errors = state[:, :3] - cmd
                samples.extend(errors[valid].cpu().tolist())
                upright.extend(env.last_upright.cpu().tolist())
                heading_errors.extend(env.last_heading_error.cpu().tolist())
                switched = (env.target_gait() != previous) & ~done.bool()
                active = env.active_gait()
                selected = action.flatten().long()
                if env.rule_pd_stand:
                    rule_stand = info["rule_stand"]
                    switched = switched & ~rule_stand
                    selected = torch.where(rule_stand, base.stand_index, selected)
                    active = torch.where(rule_stand & (active != base.stand_index), base.stand_index + 1, active)
                switches += int(switched.sum())
                active = active.tolist()
                for index, gait in enumerate(selected.tolist()):
                    counts[gait] += 1
                    active_counts[active[index]] += 1
                    writer.writerow((step+1, index, names[gait], float(cmd[index,0]), float(state[index,0]),
                                     float(cmd[index,1]), float(state[index,1]), float(cmd[index,2]), float(state[index,2]),
                                     float(env.last_upright[index]), float(env.last_heading_error[index]),
                                     float(reward[index]), int(env.last_falls[index]), int(done[index]),
                                     float(state[index,3]), *env.unwrapped.metrics[index].cpu().tolist(),
                                     names[active[index]], float(env.last_min_height[index])))
                ages[done.bool()] = 0
                rewards.append(float(reward.mean()))
                falls += int(env.last_falls.sum())
                resets += int(done.sum())
                timeouts += int((done.bool() & ~env.last_falls).sum())
        finally:
            env.frame_callback = None
            env.trace_callback = None
    errors = np.asarray(samples).reshape(-1, 3)
    result = dict(decisions=steps, num_envs=env.num_envs, seconds_per_env=steps*env.hold_steps*env.unwrapped.step_dt,
                  total_falls=falls, total_resets=resets, total_timeouts=timeouts,
                  gait_counts=dict(zip(names,counts)), switches=switches,
                  active_gait_counts=dict(zip(names,active_counts)),
                  mean_reward=float(np.mean(rewards)), steady_samples=len(samples),
                  steady_vx_rmse=float(np.sqrt(np.mean(errors[:,0]**2))) if len(errors) else None,
                  steady_vy_rmse=float(np.sqrt(np.mean(errors[:,1]**2))) if len(errors) else None,
                  steady_yaw_rmse=float(np.sqrt(np.mean(errors[:,2]**2))) if len(errors) else None,
                  heading_rmse=float(np.sqrt(np.mean(np.asarray(heading_errors)**2))),
                  max_heading_error=float(np.max(np.abs(heading_errors))),
                  upright_within_45deg=float(np.mean(np.asarray(upright)>2**-.5)), video=str(video) if video else None)
    result.update(transition_method=env.unwrapped.cfg.transition_method,
                  learned_stand=env.unwrapped.cfg.learned_stand,
                  transition_warmup_s=env.unwrapped.cfg.transition_warmup_s,
                  transition_leg_length=env.unwrapped.cfg.transition_leg_length,
                  transition_max_speed=env.unwrapped.cfg.transition_max_speed,
                  transition_trace=str(trace_path) if trace_path else None,
                  pair_dwell_times=getattr(env,"pair_dwell_times",[4.]))
    if vx_schedule:
        result.update(vx_schedule=list(vx_schedule), speed_segment_seconds=speed_segment_seconds)
    if lateral_impulse:
        result['lateral_impulse'] = list(lateral_impulse)
    if getattr(policy, "metadata", None) is not None:
        result["selector"] = policy.metadata
    output.with_suffix(".summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print("SELECTOR_EVALUATION " + json.dumps(result), flush=True)
