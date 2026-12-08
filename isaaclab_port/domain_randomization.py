"""Go2 simulation randomization for flat-ground locomotion training and replay."""

import json

import torch
import warp as wp

from isaaclab.envs.mdp import randomize_rigid_body_mass, randomize_rigid_body_material
from isaaclab.managers import EventTermCfg, SceneEntityCfg
from isaaclab.utils import configclass


TRAIN_DOMAIN = {
    "base_mass_scale": (.85, 1.15),
    "foot_static_friction": (.55, 1.25),
    "foot_dynamic_friction": (.5, 1.15),
    "motor_torque_scale": (.9, 1.1),
    "reset_joint_position_radius_rad": .025,
    "reset_joint_velocity_radius_rad_s": .05,
    "joint_position_noise_rad": .005,
    "joint_velocity_noise_rad_s": .15,
    "projected_gravity_noise": .01,
}
STRESS_DOMAIN = {
    "base_mass_scale": (1.20, 1.20),
    "foot_static_friction": (.45, .45),
    "foot_dynamic_friction": (.40, .40),
}


@configclass
class DomainEvents:
    base_mass = EventTermCfg(func=randomize_rigid_body_mass, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names="base"),
        "mass_distribution_params": TRAIN_DOMAIN["base_mass_scale"],
        "operation": "scale",
        "recompute_inertia": True,
    })
    foot_material = EventTermCfg(func=randomize_rigid_body_material, mode="startup", params={
        "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
        "static_friction_range": TRAIN_DOMAIN["foot_static_friction"],
        "dynamic_friction_range": TRAIN_DOMAIN["foot_dynamic_friction"],
        "restitution_range": (0., 0.),
        "num_buckets": 64,
        "make_consistent": True,
    })


def configure_domain(cfg, mode):
    cfg.domain_randomization = mode
    cfg.events = DomainEvents()
    if cfg.training_stage == "wtw-fixed":
        cfg.events.base_mass.params.update(mass_distribution_params=(-1., 3.), operation="add")
        cfg.events.foot_material.params.update(static_friction_range=(.1, 3.),
                                               dynamic_friction_range=(.1, 3.),
                                               restitution_range=(0., .4))
    if mode == "stress":
        cfg.events.base_mass.params["mass_distribution_params"] = STRESS_DOMAIN["base_mass_scale"]
        cfg.events.foot_material.params.update(static_friction_range=STRESS_DOMAIN["foot_static_friction"],
                                               dynamic_friction_range=STRESS_DOMAIN["foot_dynamic_friction"],
                                               num_buckets=1)


class LocomotionNoise:
    def __init__(self, env):
        self.generator = torch.Generator(device=env.device).manual_seed(env.cfg.seed + 2718)
        self.torque_scale = env.commands.new_ones(env.num_envs, 1)

    def reset(self, ids, position, velocity):
        self.torque_scale[ids] = position.new_empty(len(ids), 1).uniform_(
            *TRAIN_DOMAIN["motor_torque_scale"], generator=self.generator)
        position_radius = TRAIN_DOMAIN["reset_joint_position_radius_rad"]
        velocity_radius = TRAIN_DOMAIN["reset_joint_velocity_radius_rad_s"]
        position = position + torch.empty_like(position).uniform_(-position_radius, position_radius, generator=self.generator)
        velocity = velocity + torch.empty_like(velocity).uniform_(-velocity_radius, velocity_radius, generator=self.generator)
        return position, velocity

    def observe(self, gravity, position, velocity):
        gravity = torch.nn.functional.normalize(gravity + self._normal(gravity, "projected_gravity_noise"), dim=-1)
        return (gravity, position + self._normal(position, "joint_position_noise_rad"),
                velocity + self._normal(velocity, "joint_velocity_noise_rad_s"))

    def _normal(self, value, setting):
        return torch.empty_like(value).normal_(std=TRAIN_DOMAIN[setting], generator=self.generator)


def foot_materials(env):
    robot = env.robot
    foot_ids, _ = robot.find_bodies(env.foot_paths)
    shapes_per_link = [robot._physics_sim_view.create_rigid_body_view(path).max_shapes
                       for path in robot.root_view.link_paths[0]]
    offsets = [sum(shapes_per_link[:body_id]) for body_id in foot_ids]
    materials = wp.to_torch(robot.root_view.get_material_properties())
    return torch.cat([materials[:, start:start + shapes_per_link[body_id]]
                      for body_id, start in zip(foot_ids, offsets)], dim=1)


def domain_settings(env):
    """Read back startup properties from PhysX for the run record."""
    robot = env.robot
    base_ids, _ = robot.find_bodies("base")
    feet = foot_materials(env)

    def bounds(values):
        return [float(values.min()), float(values.max())]

    mode = env.cfg.domain_randomization
    config = {} if env.cfg.training_stage == "wtw-fixed" else (TRAIN_DOMAIN if mode == "train" else STRESS_DOMAIN)
    result = {"mode": mode, **config,
              "observed_base_mass_kg": bounds(robot.data.body_mass.torch[:, base_ids]),
              "observed_foot_static_friction": bounds(feet[..., 0]),
              "observed_foot_dynamic_friction": bounds(feet[..., 1]),
              "observed_foot_restitution": bounds(feet[..., 2])}
    print("LOWLEVEL_DOMAIN " + json.dumps(result), flush=True)
    return result
