"""Pre-reset telemetry at the environment step rate for gait-transition comparisons."""
import csv

import torch


class TransitionTrace:
    def __init__(self, stream):
        self.writer = csv.writer(stream)
        self.writer.writerow(("time_s", "env", "age_s", "source", "target", "accepted", "progress", "duration_s",
            "vx_cmd", "vy_cmd", "yaw_cmd", "frequency", "phase", "offset", "bound", "duty", "clock_frequency",
            "roll", "pitch", "upright_cos", "base_z", "vx", "vy", "yaw_rate", "torque_peak", "saturation",
            "cot", "contact_error", "terminated", "timeout",
            "phase_fl", "phase_fr", "phase_rl", "phase_rr", "contact_fl", "contact_fr", "contact_rl", "contact_rr",
            "world_x", "world_y", "positive_joint_power_w", "reward_torque_saturation", "reward_cycle_work",
            "paper_request_changed"))

    def __call__(self, wrapper, valid, terminated, truncated, accepted, profile, progress, duration, age, command):
        env = wrapper.unwrapped
        clock = profile[:,0] if env.phase_frequency is None else env.phase_frequency
        duration = torch.zeros_like(progress) + duration
        request_changed = env.paper_switched if env.uses_paper_reward else torch.zeros_like(terminated)
        values = torch.cat((
            (age * env.step_dt + env.step_dt)[:,None], wrapper.transition_source[:,None], wrapper.gait[:,None],
            accepted[:,None], progress[:,None], duration[:,None], command,
            profile, clock[:,None], env.replay_rollpitch, env.replay_upright[:,None],
            env.replay_state[:,:4][:,[3,0,1,2]], env.replay_torque[:,None], env.replay_saturation[:,None],
            env.replay_metrics[:,[0,2]], terminated[:,None], (truncated & ~terminated)[:,None],
            env.replay_phase, env.replay_contacts, env.replay_position[:, :2], env.replay_positive_power[:, None],
            env.replay_metrics[:, [1, 3]], request_changed[:, None]), dim=-1)
        indices = valid.nonzero().flatten()
        ids = indices.cpu().tolist()
        rows = values[indices].cpu().tolist()
        time_s = (wrapper.low_step_count + 1) * env.step_dt
        self.writer.writerows((time_s, i, *row) for i, row in zip(ids,rows))
