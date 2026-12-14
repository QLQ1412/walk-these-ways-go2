"""Go2 selector reward and command curriculum for the v8 experiment."""

import torch


REWARD = {
    "survival_per_s": 1.3,
    "forward_bonus": .85,
    "forward_scale_m_s": .30,
    "forward_error": 3.5,
    "lateral_error": .8,
    "yaw_error": .15,
    "tilt_cost": .8,
    "roll_pitch_rate_cost": .025,
    "positive_power_cost": .035,
    "fall_cost": 4.,
    "accepted_switch_cost": .003,
}
RUN_REWARD = {
    **REWARD,
    "survival_per_s": 2.,
    "forward_error": 5.,
    "lateral_error": .35,
    "positive_power_cost": .90,
    "energy_speed_floor": .40,
    "accepted_switch_cost": .05,
}
WEIGHTED_REWARD = {
    **RUN_REWARD,
    "accepted_switch_cost": 0.,
    "paper_switch_weight": .4,
    "trot_bonus_per_s": .50,
    "run_bonus_per_s": .60,
    "trot_preference_m_s": (1., 1.45),
    "run_preference_m_s": (1.45, 1.8),
}
REWARD_PROFILES = {"v8": REWARD, "v8-run": RUN_REWARD, "v8-weighted": WEIGHTED_REWARD}
PAPER_CONTACT_SPEED_WINDOW_M_S = (.15, .30, .90, 1.20)
PAPER_LOW_SPEED_FORWARD_ERROR_SCALE_M_S = .20
STAND_LOW_TARGET_STOP_PROBABILITY = .30
CURRICULUM = {
    "forward_bins_m_s": (0., .5, 1.1, 1.55, 1.8, 2.),
    "forward_bin_weights": (12, 25, 13, 15, 35),
    "command_interval_s": 4.,
    "low_to_high_probability": .45,
    "high_to_low_probability": .40,
    "hold_probability": .25,
    "ramp_seconds": (0., .6),
    "lateral_kick_probability_on_hold": .4,
    "lateral_kick_m_s": (.35, .7),
}


def low_speed_reward_window(forward_command):
    start, full, fade, end = PAPER_CONTACT_SPEED_WINDOW_M_S
    speed = forward_command.abs()
    rise = (speed - start) / (full - start)
    fall = (end - speed) / (end - fade)
    window = torch.minimum(rise, fall).clamp(0., 1.)
    return window.square() * (3. - 2. * window)


def low_speed_forward_loss(forward_error):
    return -torch.expm1(-(forward_error / PAPER_LOW_SPEED_FORWARD_ERROR_SCALE_M_S).square())


def reward_terms(error, gravity, angular, torque, dq, mass, fell, dt,
                 settings=REWARD, forward_velocity=None):
    forward, lateral, yaw = error.abs().unbind(dim=-1)
    power = (torque * dq).clamp_min(0.).sum(-1) / (mass * 9.81)
    if "energy_speed_floor" in settings:
        power = power / forward_velocity.abs().clamp_min(settings["energy_speed_floor"])
    return {
        "forward": dt * (settings["forward_bonus"] * (-forward.square() /
            settings["forward_scale_m_s"]**2).exp() - settings["forward_error"] * forward),
        "lateral_yaw": -dt * (settings["lateral_error"] * lateral + settings["yaw_error"] * yaw),
        "stability": -dt * (settings["tilt_cost"] * gravity[:, :2].square().sum(-1)
            + settings["roll_pitch_rate_cost"] * angular[:, :2].square().sum(-1)),
        "power": -dt * settings["positive_power_cost"] * power,
        "fall": -settings["fall_cost"] * fell.float(),
    }


def gait_preference_bonus(forward_command, forward_error, gait_mix, upright, angular, fell, dt, settings):
    """Reward the gait being executed, with smooth weights at the speed boundaries."""
    speed = forward_command.clamp_min(0.)
    trot_start, trot_end = settings["trot_preference_m_s"]
    run_start, run_end = settings["run_preference_m_s"]
    trot = ((trot_end - speed) / (trot_end - trot_start)).clamp(0., 1.)
    run = ((speed - run_start) / (run_end - run_start)).clamp(0., 1.)
    trot = trot.square() * (3. - 2. * trot) * (speed / .25).clamp(0., 1.)
    run = run.square() * (3. - 2. * run)
    # Leave recovery actions eligible when the robot is tilted or rotating rapidly.
    stable = ((upright - .966) / (.995 - .966)).clamp(0., 1.)
    stable *= ((3. - angular[:, :2].norm(dim=-1)) / 2.).clamp(0., 1.)
    tracking = (-(forward_error / .45).square()).exp()
    return dt * stable * tracking * (~fell) * (settings["trot_bonus_per_s"]*trot*gait_mix[:, 0]
                                              + settings["run_bonus_per_s"]*run*gait_mix[:, 1])


def sample_targets(old, sampled_forward, at_reset, random):
    """Mix plateau, acceleration, braking, and independently sampled commands."""
    mode, fraction, vy, yaw, ramp = random.unbind(dim=-1)
    high = old[:, 0] >= 1.55
    low = old[:, 0] <= 1.1
    hold = ~at_reset & (mode < CURRICULUM["hold_probability"])
    cross = mode - CURRICULUM["hold_probability"]
    accelerate = ~at_reset & ~hold & low & (cross < CURRICULUM["low_to_high_probability"])
    brake = ~at_reset & ~hold & high & (cross < CURRICULUM["high_to_low_probability"])
    forward = torch.where(accelerate, 1.8 + .2 * fraction, sampled_forward)
    forward = torch.where(brake, .35 + .55 * fraction, forward)
    target = torch.stack((forward, .12 * vy - .06, .24 * yaw - .12), dim=-1)
    target = torch.where(hold[:, None], old, target)
    return target, ramp * CURRICULUM["ramp_seconds"][1], hold
