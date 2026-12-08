"""Compare automatic, Trot, and Run decisions after the same speed ramp."""

import json
from statistics import mean

import torch


@torch.inference_mode()
def diagnose(selector, policy, speeds, segment_seconds, output):
    env = selector.unwrapped
    reward_term_names = env.reward_term_names
    names = selector.action_names
    run_index = names.index("running")
    decision_dt = selector.hold_steps * env.step_dt
    segment_steps = round(segment_seconds / decision_dt)
    branches = {}
    first_observation = None

    def observe_at(speed):
        env.commands[:, 0] = speed
        return selector.get_observations()

    for name in ("automatic", "trotting", "running"):
        selector.trace_callback = None
        selector.low_step_count = 0
        selector.reset()
        for speed in speeds[:-1]:
            for _ in range(segment_steps):
                selector.step(policy(observe_at(speed)))

        at_branch = observe_at(speeds[-1])["policy"]
        if first_observation is None:
            first_observation = at_branch.clone()
        difference = (at_branch - first_observation).abs()
        decisions = []
        if name != "automatic":
            forced = torch.full((env.num_envs, 1), names.index(name), device=env.device)

        low_terms = []
        accepted_run_entry = None

        def capture(wrapper, valid, terminated, truncated, accepted, profile, progress, duration, age, command):
            nonlocal accepted_run_entry
            if not low_terms:
                accepted_run_entry = accepted & (wrapper.gait == run_index)
            low_terms.append(torch.where(valid[:, None], env.replay_reward_terms, 0.))

        selector.trace_callback = capture
        try:
            for _ in range(segment_steps):
                obs = observe_at(speeds[-1])
                probs = policy.mlp(policy.get_latent(obs)).softmax(-1)
                action = probs.argmax(-1, keepdim=True) if name == "automatic" else forced
                fast_vx = env.robot.data.root_lin_vel_b.torch[:, 0].mean().item()
                want_run_entry = (action[:, 0] == run_index) & (selector.active_gait() != run_index)
                low_terms.clear()
                _, rewards, done, _ = selector.step(action)
                components = torch.stack(low_terms).mean(0)
                torch.testing.assert_close(components.sum(-1), rewards, atol=2e-6, rtol=2e-6)
                decisions.append({
                    "policy_probabilities": dict(zip(names, probs.mean(0).tolist())),
                    "requested_gaits": dict(zip(names, action.flatten().bincount(minlength=len(names)).tolist())),
                    "executed_gaits": dict(zip(names, selector.active_gait().bincount(minlength=len(names)).tolist())),
                    "run_entry_requests": int(want_run_entry.sum()),
                    "run_entry_blocked": int((want_run_entry & ~accepted_run_entry).sum()),
                    "mean_vx_at_decision_m_s": fast_vx,
                    "mean_vx_m_s": selector.last_state[:, 0].mean().item(),
                    "falls": int(selector.last_falls.sum()),
                    "resets": int(done.sum()),
                    "mean_reward": rewards.mean().item(),
                    "reward_terms": dict(zip(reward_term_names, components.mean(0).tolist())),
                })
        finally:
            selector.trace_callback = None
        late = decisions[len(decisions) // 2:]
        branches[name] = {
            "start_observation_max_difference": difference.max().item(),
            "start_observation_mean_difference": difference.mean().item(),
            "mean_reward": mean(d["mean_reward"] for d in decisions),
            "late_reward": mean(d["mean_reward"] for d in late),
            "late_mean_vx_m_s": mean(d["mean_vx_m_s"] for d in late),
            "late_reward_terms": {term: mean(d["reward_terms"][term] for d in late)
                                  for term in reward_term_names},
            "falls": sum(d["falls"] for d in decisions),
            "decisions": decisions,
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"speeds_m_s": speeds, "segment_seconds": segment_seconds,
                                  "decision_dt_s": decision_dt, "num_envs": env.num_envs,
                                  "branches": branches}, indent=2) + "\n")
    print(f"High-speed gait comparison: {output}", flush=True)
