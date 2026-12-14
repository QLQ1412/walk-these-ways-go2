"""Adapt the released A1 gait selector to the Go2 simulator."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


# These names follow the released demo's active_gaits output order.
ACTION_NAMES = ("stand", "trotting", "running", "bounding", "pronking", "limping", "ambling", "hopping")

# frequency, WTW phase/offset/bound, duty factor. The four-foot phases
# reproduce the released scheduler's relative phases up to a common offset.
GAIT_PROFILES = {
    "trotting": (1. / .4, .5, 0., 0., .5),
    "running": (1. / .3, .5, 0., 0., .4),
    "bounding": (1. / .4, 0., .5, 0., .4),
    "pronking": (1. / .5, 0., 0., 0., .5),
    "limping": (1. / .4, .75, .25, .25, .5),
    "ambling": (1. / .5, 0., .75, .5, .625),
    "hopping": (1. / .3, 0., 0., 0., .5),
}


def load_actor(directory, device):
    checkpoint = torch.load(directory / "full.pt", map_location="cpu", weights_only=True)
    actor = nn.Sequential(nn.Linear(66, 512), nn.Tanh(), nn.Linear(512, 256), nn.Tanh(),
                          nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 8))
    weights = {name.removeprefix("architecture."): value
               for name, value in checkpoint["actor_architecture_state_dict"].items()}
    actor.load_state_dict(weights)
    mean, variance = (torch.as_tensor(np.loadtxt(directory / file, dtype=np.float32), device=device)
                      for file in ("mean.csv", "var.csv"))
    if (mean.shape != (66,) or variance.shape != (66,) or not mean.isfinite().all()
            or not variance.isfinite().all() or (variance < 0.).any()):
        raise ValueError("Invalid Learning to Adapt observation statistics")
    return actor.to(device).eval().requires_grad_(False), mean, (variance + 1e-8).sqrt()


class FixedObservationNormalization(nn.Module):
    """Keep the released input calibration fixed while PPO updates the actor."""

    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("std", torch.ones(size))

    def forward(self, observations):
        return (observations - self.mean) / self.std


@torch.no_grad()
def initialize_actor(model, directory, action_names, observations):
    device = observations["policy"].device
    released, mean, std = load_actor(directory, device)
    order = torch.tensor([ACTION_NAMES.index(name) for name in action_names], device=device)
    weights = released.state_dict()
    indices = getattr(model, "paper_action_indices", None)
    if indices is None:
        weights["6.weight"] = weights["6.weight"][order]
        weights["6.bias"] = weights["6.bias"][order]
    else:
        torch.testing.assert_close(indices, order)
    model.mlp.load_state_dict(weights, strict=True)
    model.obs_normalizer.mean.copy_(mean)
    model.obs_normalizer.std.copy_(std)
    expected = released((observations["policy"] - mean) / std)[:, order]
    actual = model.gait_logits(observations) if indices is not None else model.mlp(model.get_latent(observations))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    return float((actual - expected).abs().max())


class LearningToAdaptObservation:
    """Build the paper's observation and track its history at each control tick."""

    def __init__(self, selector):
        self.selector = selector
        self.env = selector.env
        self.choice_codes = torch.tensor([ACTION_NAMES.index(name) for name in selector.action_names],
                                         device=self.env.device)
        self.last_choice = self.choice_codes.new_zeros(self.env.num_envs)
        self.last_command = self.env.commands.new_zeros(self.env.num_envs, 3)
        self.was_stance = torch.ones((self.env.num_envs, 4), dtype=torch.bool, device=self.env.device)
        self.swing_start = self.env.commands.new_zeros(self.env.num_envs, 4)
        self.ref_z = torch.zeros_like(self.swing_start)
        self.decision_dt = selector.hold_steps * self.env.step_dt

    def reset(self):
        self.advance(torch.ones_like(self.last_choice, dtype=torch.bool))

    def record(self, choice, rule_stand=None):
        self.last_choice.copy_(self.choice_codes[choice])
        if rule_stand is not None:
            self.last_choice.masked_fill_(rule_stand, ACTION_NAMES.index("stand"))
        self.last_command.copy_(self.env.commands[:, :3])

    def advance(self, reset):
        """Track reference foot heights on the low-level clock and clear completed episodes."""
        env = self.env
        height = (env.robot.data.body_pos_w.torch[:, env.foot_body_ids, 2]
                  - env.terrain.env_origins[:, 2:3])
        phase = env._foot_phase()
        duty = env.commands[:, 8:9]
        stance = phase < duty
        lift = self.was_stance & ~stance
        self.swing_start.copy_(torch.where(lift | reset[:, None], height, self.swing_start))
        self.was_stance.copy_(stance)
        progress = ((phase - duty) / (1. - duty)).clamp(0., 1.)
        # Match the released vertical cubic swing profile using Go2's actual
        # lift-off height and the current terrain tile's reference origin.
        blend = torch.where(progress < .5, 2. * progress, 2. * progress - 1.)
        blend = blend.square() * (3. - 2. * blend)
        apex = self.swing_start + .3 * .2926
        swing = torch.where(progress < .5, torch.lerp(self.swing_start, apex, blend),
                            apex + (.02 - apex) * blend)
        self.ref_z.copy_(torch.where(stance, height, swing))
        self.last_choice[reset] = 0
        self.last_command[reset] = 0.

    def observe(self):
        env = self.env
        data = env.robot.data
        stand = env.stand_control
        stance = env._foot_phase() < env.commands[:, 8:9]
        stance_time = env.commands[:, 8] / env.commands[:, 4]
        transitioning = ~self.selector.scheduler.ready
        if stand is not None:
            stance_time = torch.where(stand.weight >= 1., 1., stance_time)
            transitioning |= ~stand.settled
        stability = (9.81 / .4) * stance_time.square()
        acceleration = (env.commands[:, :3] - self.last_command) / self.decision_dt
        return torch.cat((
            stance, env.foot_contacts(), env.commands[:, :3], env.torque, -data.projected_gravity_b.torch,
            data.root_lin_vel_b.torch, data.root_ang_vel_b.torch, self.last_choice[:, None], self.ref_z,
            data.joint_pos.torch[:, env.joints], data.joint_vel.torch[:, env.joints], acceleration,
            stability[:, None], transitioning[:, None],
        ), dim=-1)


class LearningToAdaptSelector:
    """Evaluate the released A1 policy using the shared observation builder."""

    def __init__(self, selector, directory, selection):
        env = selector.unwrapped
        self.actor, self.mean, self.std = load_actor(directory, env.device)
        self.selection = selection
        self.action_map = torch.tensor([selector.action_names.index(name) for name in ACTION_NAMES],
                                       device=env.device)
        self.metadata = {"model": "learning_to_adapt/pi_gs", "policy_dir": str(directory),
                         "input_dim": 66, "selection": selection,
                         "decision_hz": 1. / (selector.hold_steps * env.step_dt), "action_order": ACTION_NAMES}

    @torch.no_grad()
    def __call__(self, obs):
        logits = self.actor((obs["policy"] - self.mean) / self.std)
        if not logits.isfinite().all():
            raise RuntimeError("Non-finite Learning to Adapt logits")
        choice = Categorical(logits=logits).sample() if self.selection == "sample" else logits.argmax(-1)
        return self.action_map[choice, None]
