"""Replay released Go2 policy or train an Isaac Lab PPO baseline."""
import argparse
import csv
import math
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from gait_profiles import ADAPT_GAITS
import traceback

ROOT = Path(__file__).resolve().parents[1]
PRETRAIN = ROOT / "runs/gait-conditioned-agility/pretrain-go2/train/142238.667503/checkpoints"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("play", "train", "adapt-train", "adapt-play"), default="play")
    parser.add_argument("--selector-checkpoint", type=Path, help="Resume or replay a gait selector.")
    parser.add_argument("--lowlevel-checkpoint", type=Path, help="Freeze a validated WTW checkpoint in selector modes.")
    parser.add_argument("--selector-baseline", choices=("trained", "trot", "run", "random", "cycle", "pairs", "stop-start", *ADAPT_GAITS), default="trained",
                        help="Evaluate a selector against fixed Trot or uniform random choices.")
    parser.add_argument("--gait-hold-steps", type=int, default=10, help="Number of 50 Hz steps per selector decision.")
    parser.add_argument("--adapt-terrain", "--terrain", dest="adapt_terrain", choices=("flat", "rough"), default="flat",
                        help="Terrain for low-level and selector training/playback.")
    parser.add_argument("--terrain-column", type=int, choices=range(6), help="Fixed mixed-terrain column for single-robot playback.")
    parser.add_argument("--terrain-level", type=int, choices=range(4), default=1)
    parser.add_argument("--train-gaits", choices=("original", "six"), default="original",
                        help="Gait command sampling in low-level training.")
    parser.add_argument("--training-stage", choices=("legacy", "flat-stage1", "flat-heading", "flat-start", "flat-transition", "flat-stand"), default="legacy")
    parser.add_argument("--lowlevel-init", choices=("random", "pretrained"), default="random",
                        help="Initialize the trainable actor from the released WTW networks.")
    parser.add_argument("--actor-learning-rate", type=float, default=None,
                        help="Override the WTW actor learning rate, including after checkpoint restore.")
    parser.add_argument("--yaw-feedback-gain", type=float, default=None,
                        help="Filtered gyro yaw feedback; inherited from checkpoint metadata when omitted.")
    parser.add_argument("--yaw-feedback-filter", choices=("ema", "cycle", "gait"), default=None)
    parser.add_argument("--heading-feedback-gain", type=float, default=None)
    parser.add_argument("--yaw-feedback-limit", type=float, default=None)
    parser.add_argument("--pronk-heading-gain-scale", type=float, default=None)
    parser.add_argument("--spawn-height", type=float, default=None)
    parser.add_argument("--startup-mode", choices=("legacy", "blend", "history"), default=None)
    parser.add_argument("--transition-seconds", type=float, default=.1)
    parser.add_argument("--transition-method", choices=("fixed", "bgs", "tfgait"), default="fixed")
    parser.add_argument("--enable-stand", action="store_true", help="Add Stand as the seventh selector action.")
    parser.add_argument("--start-standing", action="store_true", help="Start zero-speed evaluation in Stand.")
    parser.add_argument("--lateral-impulse", type=float, nargs=2, metavar=("TIME_S", "DELTA_V_M_S"),
                        help="Add a one-time lateral base velocity in adapt-play, alternating direction by environment.")
    parser.add_argument("--transition-leg-length", type=float, default=.426)
    parser.add_argument("--transition-max-speed", type=float, default=2.5)
    parser.add_argument("--transition-trace", action="store_true", help="Write 50 Hz transition telemetry beside the replay CSV.")
    parser.add_argument("--transition-warmup-seconds", type=float, default=0., help="Use the fixed scheduler first for matched-state comparisons.")
    parser.add_argument("--pair-dwell-times", type=float, nargs="+", default=[4.],
                        help="Per-group dwell times for pairs baseline; each group contains all 30 ordered pairs.")
    parser.add_argument("--pair-max-switches", type=int, default=0, help="Stop alternating after this many hot switches (0: unlimited).")
    parser.add_argument("--pair-source", choices=tuple(ADAPT_GAITS))
    parser.add_argument("--pair-target", choices=tuple(ADAPT_GAITS))
    parser.add_argument("--terrain-profile", choices=("standard", "challenging"), default="standard")
    parser.add_argument("--selector-reward", choices=("paper", "legacy", "balanced", "physical"),
                        help="Selector objective. Defaults to paper with --enable-stand and legacy otherwise.")
    parser.add_argument("--selector-entropy-coef", type=float, default=.01)
    parser.add_argument("--startup-penalty-scale", type=float, default=1.)
    parser.add_argument("--train-switches", action="store_true", help="Train low-level hot gait changes every two seconds.")
    parser.add_argument("--train-stable-fraction",type=float,default=.25)
    parser.add_argument("--train-dwell",type=float,nargs=2,default=[2.,4.])
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gait", choices=(*ADAPT_GAITS, "pacing"), default="pronking",
                        help="Fixed gait in play, or initial profile in adaptation modes.")
    parser.add_argument("--vx", type=float, default=1.5)
    parser.add_argument("--vx-schedule", nargs="+", type=float,
                        help="Forward speeds for successive equal-duration segments in adapt-play.")
    parser.add_argument("--eval-vx-ceiling", type=float, default=1.2,
                        help="Allow a higher forward command only in a scripted simulation evaluation.")
    parser.add_argument("--speed-segment-seconds", type=float, default=4.)
    parser.add_argument("--vy", type=float, default=0.)
    parser.add_argument("--yaw-rate", type=float, default=0.)
    parser.add_argument("--frequency", type=float, default=3.)
    parser.add_argument("--duty", type=float, default=.5)
    parser.add_argument("--lag", type=int, default=6)
    parser.add_argument("--actuator", choices=("network", "pd"), default="network")
    parser.add_argument("--collision-only", action="store_true", help="Import physics geometry without visual meshes.")
    parser.add_argument("--urdf", type=Path, default=ROOT / "resources/robots/go2/urdf/go2.urdf")
    parser.add_argument("--checkpoints", type=Path, default=PRETRAIN)
    parser.add_argument("--motor-file", type=Path, default=ROOT / "resources/actuator_nets/unitree_go1.pt")
    parser.add_argument("--checkpoint", type=Path, help="Resume or play a checkpoint from this port's PPO baseline.")
    parser.add_argument("--output", type=Path, help="Replay CSV or PPO run directory.")
    parser.add_argument("--gait-suite", action="store_true", help="Evaluate all six fixed gait profiles in play mode.")
    parser.add_argument("--eval-gaits", nargs="+", choices=tuple(ADAPT_GAITS), help="Subset for --gait-suite diagnostics.")
    parser.add_argument("--video-dir", type=Path, help="Record fixed-gait play videos at 25 FPS (enable cameras).")
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.selector_reward is None:
        args.selector_reward = "paper" if args.enable_stand else "legacy"
    if not math.isfinite(args.transition_seconds) or args.transition_seconds < .1:
        parser.error("--transition-seconds must be at least 0.1.")
    if any(not math.isfinite(v) or v <= 0 for v in (args.transition_leg_length, args.transition_max_speed)):
        parser.error("Transition leg length and maximum speed must be finite and positive.")
    decision_dt = .02 * args.gait_hold_steps
    if not math.isfinite(args.transition_warmup_seconds) or args.transition_warmup_seconds < 0 or abs(args.transition_warmup_seconds/decision_dt-round(args.transition_warmup_seconds/decision_dt))>1e-5:
        parser.error("Transition warmup must be nonnegative and a multiple of the selector interval.")
    if bool(args.pair_source) != bool(args.pair_target) or (args.pair_source and args.pair_source == args.pair_target):
        parser.error("Specify two distinct --pair-source and --pair-target gaits together.")
    if any(not math.isfinite(v) or v < 2.5 or abs(v/decision_dt-round(v/decision_dt)) > 1e-5 for v in args.pair_dwell_times):
        parser.error("Pair dwell times must be at least 2.5 s and multiples of the selector decision interval.")
    if args.pair_max_switches < 0:
        parser.error("--pair-max-switches must be nonnegative.")
    if args.transition_trace and args.mode != "adapt-play":
        parser.error("--transition-trace requires adapt-play.")
    if args.transition_method != "fixed" and not (args.mode.startswith("adapt-") or (args.mode == "train" and args.train_switches)):
        parser.error("BGS/TFGait require an adaptation mode or low-level --train-switches training.")
    if args.enable_stand and (not args.mode.startswith("adapt-") or args.transition_method == "fixed"
                              or args.transition_warmup_seconds or args.gait != "trotting"):
        parser.error("Stand requires a selector mode with BGS/TFGait, Trot boot and no fixed warmup.")
    if args.selector_baseline == "stop-start" and (not args.enable_stand or args.mode != "adapt-play"):
        parser.error("stop-start requires adapt-play with --enable-stand.")
    if not math.isfinite(args.selector_entropy_coef) or args.selector_entropy_coef < 0:
        parser.error("--selector-entropy-coef must be finite and nonnegative.")
    if not math.isfinite(args.startup_penalty_scale) or args.startup_penalty_scale <= 0:
        parser.error("--startup-penalty-scale must be finite and positive.")
    if not math.isfinite(args.train_stable_fraction) or not 0<=args.train_stable_fraction<=1:
        parser.error("--train-stable-fraction must be in [0,1].")
    if any(not math.isfinite(v) for v in args.train_dwell) or not 1.2<args.train_dwell[0]<=args.train_dwell[1]:
        parser.error("Require 1.2 < minimum training dwell <= maximum dwell.")
    if args.training_stage in ("flat-transition", "flat-stand") and args.mode == "train" and (
            not args.train_switches or args.train_gaits != "six" or args.transition_method == "fixed"):
        parser.error("Flat transition training requires --train-switches --train-gaits six and BGS/TFGait.")
    if args.training_stage == "flat-stand" and args.mode != "train":
        parser.error("Use a trained flat-stand checkpoint with --mode adapt-play --enable-stand for standing evaluation.")
    if not 1.2 <= args.eval_vx_ceiling <= 2.5:
        parser.error("--eval-vx-ceiling must be between 1.2 and 2.5 m/s.")
    if args.eval_vx_ceiling > 1.2 and (args.mode != "adapt-play" or args.vx_schedule is None):
        parser.error("A higher --eval-vx-ceiling requires a scripted adapt-play --vx-schedule.")
    if args.vx_schedule is not None:
        if args.mode != "adapt-play":
            parser.error("--vx-schedule requires adapt-play.")
        if any(not math.isfinite(v) or not (.5 <= v <= args.eval_vx_ceiling or (args.enable_stand and v == 0.)) for v in args.vx_schedule):
            parser.error(f"Use scheduled speeds between 0.5 and {args.eval_vx_ceiling} m/s, or zero with --enable-stand.")
        if not math.isfinite(args.speed_segment_seconds) or args.speed_segment_seconds < .02 * args.gait_hold_steps:
            parser.error("Speed segments must last at least one selector decision.")
        args.vx = args.vx_schedule[0]
    if args.start_standing and (args.mode != "adapt-play" or not args.enable_stand or
                                any((args.vx, args.vy, args.yaw_rate)) or not args.lowlevel_checkpoint):
        parser.error("--start-standing requires adapt-play, --enable-stand, a checkpoint and a zero initial command.")
    if args.lateral_impulse:
        time_s, delta_v = args.lateral_impulse
        if (args.mode != "adapt-play" or not all(map(math.isfinite, (time_s, delta_v)))
                or not 0. < time_s < args.steps * decision_dt or not 0. < delta_v <= 1.
                or abs(time_s / decision_dt - round(time_s / decision_dt)) > 1e-6):
            parser.error("Use an adapt-play decision boundary inside the replay and a lateral increment in (0, 1] m/s.")
    if args.gait_suite and args.mode != "play":
        parser.error("--gait-suite requires --mode play.")
    if args.video_dir and args.mode not in ("play", "adapt-play"):
        parser.error("--video-dir requires --mode play or adapt-play.")
    if args.gait_suite and not args.checkpoint:
        parser.error("--gait-suite requires a trained low-level --checkpoint.")
    if args.video_dir:
        args.enable_cameras = True
    if args.terrain_column is not None and (args.adapt_terrain != "rough" or args.num_envs != 1 or args.mode.endswith("train")):
        parser.error("--terrain-column requires rough-terrain single-robot playback.")
    if min(args.steps, args.iterations, args.num_envs, args.gait_hold_steps) < 1 or args.lag < 0 or not 0 < args.duty < 1:
        parser.error("Require positive counts, nonnegative lag and 0 < duty < 1.")
    adaptive = args.mode.startswith("adapt-")
    if args.actor_learning_rate is not None and (args.actor_learning_rate <= 0 or adaptive):
        parser.error("--actor-learning-rate must be positive and is for low-level training.")
    if args.yaw_feedback_gain is not None and not 0 <= args.yaw_feedback_gain <= 5:
        parser.error("--yaw-feedback-gain must be between 0 and 5.")
    if args.heading_feedback_gain is not None and not 0 <= args.heading_feedback_gain <= 20:
        parser.error("--heading-feedback-gain must be between 0 and 20.")
    if args.yaw_feedback_limit is not None and not 0 < args.yaw_feedback_limit <= 3:
        parser.error("--yaw-feedback-limit must be between 0 and 3.")
    if args.pronk_heading_gain_scale is not None and not 0 <= args.pronk_heading_gain_scale <= 1:
        parser.error("--pronk-heading-gain-scale must be between 0 and 1.")
    if args.spawn_height is not None and not .25 <= args.spawn_height <= .6:
        parser.error("--spawn-height must be between 0.25 and 0.6 m.")
    if args.training_stage.startswith("flat-") and (adaptive or args.adapt_terrain != "flat"):
        parser.error("flat stages require low-level modes and flat terrain.")
    if adaptive and args.lowlevel_init != "random":
        parser.error("--lowlevel-init is for low-level modes.")
    if adaptive and args.gait not in ADAPT_GAITS:
        parser.error("Pacing is available in fixed-gait mode only.")
    if not adaptive and args.gait in ("running", "limping", "hopping") and not args.checkpoint and args.mode != "train" and args.lowlevel_init != "pretrained":
        parser.error("Use a low-level --checkpoint or an adaptation mode for the additional gait profiles.")
    if args.mode == "adapt-play" and args.selector_baseline == "trained" and not args.selector_checkpoint:
        parser.error("--mode adapt-play requires --selector-checkpoint.")
    if not adaptive and args.selector_checkpoint:
        parser.error("--selector-checkpoint requires an adaptation mode.")
    if not adaptive and args.lowlevel_checkpoint:
        parser.error("--lowlevel-checkpoint requires an adaptation mode.")
    if adaptive and args.checkpoint:
        parser.error("Adaptation uses the frozen upstream WTW weights. Use --selector-checkpoint for the selector.")
    files = [args.urdf]
    if args.selector_checkpoint:
        files.append(args.selector_checkpoint)
    if args.lowlevel_checkpoint:
        files.append(args.lowlevel_checkpoint)
    if args.actuator == "network":
        files.append(args.motor_file)
    if args.checkpoint:
        files.append(args.checkpoint)
    if (not args.checkpoint and args.mode == "play") or adaptive or args.lowlevel_init == "pretrained":
        files.extend(args.checkpoints / file for file in ("body_latest.jit", "adaptation_module_latest.jit"))
    for file in files:
        if not file.is_file():
            parser.error(f"Missing model or checkpoint file: {file}")
    return args, AppLauncher


def runner_for(env, args, log_dir=None, selector=False):
    import torch
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    settings = RslRlOnPolicyRunnerCfg(
        experiment_name="go2_clock", num_steps_per_env=24, max_iterations=args.iterations, save_interval=100,
        obs_groups={"actor": ["policy"], "critic": ["policy"]},
        actor=RslRlMLPModelCfg(
            hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.5),
        ),
        critic=RslRlMLPModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=False),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.01, num_learning_epochs=4,
            num_mini_batches=4, learning_rate=3e-4, schedule="fixed", gamma=.99, lam=.95,
            desired_kl=.01, max_grad_norm=1.,
        ),
    )
    settings_dict = settings.to_dict()
    # Isaac Lab 3.0 still serializes legacy model options removed by RSL-RL 5.
    for model in ("actor", "critic"):
        for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
            settings_dict[model].pop(key, None)
    if selector:
        settings_dict["algorithm"]["entropy_coef"] = args.selector_entropy_coef
        head = "StandGaitCategorical" if args.enable_stand else "GaitCategorical"
        settings_dict["actor"]["distribution_cfg"] = {"class_name": f"gait_adaptation:{head}"}
        settings_dict["actor"]["obs_normalization"] = True
        settings_dict["critic"]["obs_normalization"] = True
    warmstart = args.lowlevel_init == "pretrained" and not selector
    if args.checkpoint and not selector:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        warmstart = "mlp.adaptation.0.weight" in state["actor_state_dict"]
        del state
    if warmstart:
        settings_dict["actor"].update(class_name="wtw_actor:WtwActor", checkpoint_dir=str(args.checkpoints))
        settings_dict["actor"]["distribution_cfg"].update(init_std=.1, std_range=(.05, .2), learn_std=False)
        settings_dict["algorithm"]["entropy_coef"] = 0.
        settings_dict["critic"]["obs_normalization"] = True
    vec_env = env if selector else RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(vec_env, settings_dict, log_dir=str(log_dir) if log_dir else None, device=args.device)
    if warmstart:
        if args.training_stage == "flat-heading":
            # Preserve learned gait features and adaptation while correcting the
            # final joint-action mapping. The old full-network PPO could regress
            # Pronk before its yaw-tracking error had improved.
            for parameter in runner.alg.actor.mlp.parameters():
                parameter.requires_grad_(False)
            for parameter in runner.alg.actor.mlp.body[-1].parameters():
                parameter.requires_grad_(True)
        # Keep policy changes small while a newly initialized critic learns values.
        runner.alg.optimizer = torch.optim.Adam([
            {"params": [p for p in runner.alg.actor.parameters() if p.requires_grad], "lr": 1e-5},
            {"params": list(runner.alg.critic.parameters()), "lr": 3e-4},
        ])
    checkpoint = args.selector_checkpoint if selector else args.checkpoint
    if checkpoint:
        try:
            load_cfg = None
            if args.mode == "play":
                load_cfg = {"actor": True, "critic": True}
            elif args.training_stage in ("flat-heading", "flat-start", "flat-transition", "flat-stand"):
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                same_stage = (saved.get("infos") or {}).get("training_stage") == args.training_stage
                load_cfg = {"actor": True, "critic": True, "optimizer": same_stage, "iteration": same_stage}
                del saved
            runner.load(str(checkpoint), load_cfg=load_cfg, map_location=args.device)
        except RuntimeError as exc:
            if selector and "size mismatch" in str(exc):
                raise ValueError("The selector checkpoint does not match the configured observations or gait actions.") from exc
            raise
    if warmstart and args.actor_learning_rate is not None:
        # Restore optimizer moments first, then apply the explicit new step size.
        runner.alg.optimizer.param_groups[0]["lr"] = args.actor_learning_rate
    return runner


def frozen_wtw(args):
    import torch

    if args.lowlevel_checkpoint:
        from wtw_actor import WtwNetwork
        model = WtwNetwork(args.checkpoints).to(args.device).eval()
        state = torch.load(args.lowlevel_checkpoint, map_location=args.device, weights_only=False)
        weights = {key.removeprefix("mlp."): value for key, value in state["actor_state_dict"].items()
                   if key.startswith("mlp.")}
        model.load_state_dict(weights, strict=True)
        model.requires_grad_(False)

        @torch.no_grad()
        def trained_policy(obs):
            return model(obs["policy"])

        return trained_policy

    adaptation = torch.jit.load(str(args.checkpoints / "adaptation_module_latest.jit"), map_location=args.device).eval()
    body = torch.jit.load(str(args.checkpoints / "body_latest.jit"), map_location=args.device).eval()

    @torch.no_grad()
    def policy(obs):
        history = obs["policy"]
        return body(torch.cat((history, adaptation(history)), dim=-1))

    return policy


def play(env, args):
    import torch
    policy = runner_for(env, args).get_inference_policy(device=args.device) if args.checkpoint else frozen_wtw(args)

    output = args.output or Path("runs/isaaclab/go2_replay.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    resets = 0
    total_velocity = 0.
    with torch.inference_mode(), output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time_s", "env", "vx_cmd", "vx", "vy", "yaw_rate", "z", "base_contact_n", "terminated", "truncated"])
        obs = env.reset()[0]
        for step in range(args.steps):
            action = policy(obs)
            if action.shape != (args.num_envs, 12) or not torch.isfinite(action).all():
                raise ValueError(f"Unexpected policy output: {action.shape}")
            obs, _, terminated, truncated, _ = env.step(action)
            state = torch.cat((env.replay_state, terminated[:, None], truncated[:, None]), dim=-1)
            if not state.isfinite().all():
                raise RuntimeError(f"Non-finite simulator state at step {step}.")
            total_velocity += state[:, 0].mean().item()
            resets += int(terminated.sum())
            for index, values in enumerate(state.tolist()):
                writer.writerow([(step + 1) * env.step_dt, index, args.vx, *values])
    print(f"go2 replay: steps={args.steps}, observations={tuple(obs['policy'].shape)}, "
          f"mean_vx={total_velocity / args.steps:.3f} m/s, falls={resets}, csv={output}", flush=True)


def evaluate_gaits(env, args):
    """Deterministic fixed-profile evaluation, with pre-reset telemetry and optional video."""
    import json
    import numpy as np
    import torch
    from contextlib import nullcontext

    policy = runner_for(env, args).get_inference_policy(device=args.device)
    output = args.output or Path("runs/isaaclab/gait_evaluation")
    output.mkdir(parents=True, exist_ok=True)
    profiles = ADAPT_GAITS if args.gait_suite else {args.gait: ADAPT_GAITS[args.gait]}
    if args.eval_gaits:
        profiles = {name: ADAPT_GAITS[name] for name in args.eval_gaits}
    summaries = []
    for name, profile in profiles.items():
        env.commands[:, 4:9] = env.commands.new_tensor(profile)
        obs = env.reset()[0]
        ages = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        falls = torch.zeros_like(ages)
        timeouts = torch.zeros_like(ages)
        yaw_integral = torch.zeros(env.num_envs, device=env.device)
        steady_yaw_sum = torch.zeros_like(yaw_integral)
        steady_count = torch.zeros_like(yaw_integral)
        max_heading_error = torch.zeros_like(yaw_integral)
        samples, all_samples, contacts, matches, upright_samples = [], [], [], [], []
        video = args.video_dir / f"{name}.mp4" if args.video_dir else None
        if video:
            import imageio.v2 as imageio
            from PIL import Image, ImageDraw, ImageFont
            from isaacsim.core.rendering_manager import ViewportManager
            video.parent.mkdir(parents=True, exist_ok=True)
            try:
                caption_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
            except OSError:
                caption_font = ImageFont.load_default()
            writer_context = imageio.get_writer(str(video), fps=25, codec="libx264", quality=8, macro_block_size=2)
            # Initialize annotator before moving the camera each frame.
            for _ in range(8):
                env.render()
        else:
            writer_context = nullcontext()
        with torch.no_grad(), (output / f"{name}.csv").open("w", newline="") as stream, writer_context as writer:
            csv_writer = csv.writer(stream)
            csv_writer.writerow(["time_s", "env", "vx_cmd", "vx", "vy", "yaw_rate", "z", "base_contact_n",
                                 "terminated", "truncated", "FL", "FR", "RL", "RR", "contact_match", "upright_cos",
                                 "x_w", "y_w", "world_yaw", "heading_error"])
            for step in range(args.steps):
                action = policy(obs)
                if not torch.isfinite(action).all():
                    raise RuntimeError("Non-finite policy action")
                obs, _, terminated, truncated, _ = env.step(action)
                state = env.replay_state.clone()
                actual = env.replay_contacts.float()
                match = (env.replay_contacts == env.replay_stance).float().mean(-1)
                if not state.isfinite().all():
                    raise RuntimeError("Non-finite evaluation state")
                ages += 1
                falls += terminated.long()
                timeouts += truncated.long()
                valid = (ages > 50) & ~terminated & ~truncated
                yaw_integral += state[:, 2] * env.step_dt
                steady_yaw_sum += torch.where(valid, state[:, 2] - args.yaw_rate, 0.)
                steady_count += valid.float()
                max_heading_error = torch.maximum(max_heading_error, env.replay_heading_error.abs())
                samples.extend(state[valid, :3].cpu().tolist())
                contacts.extend(actual[valid].cpu().tolist())
                matches.extend(match[valid].cpu().tolist())
                upright_samples.extend(env.replay_upright.cpu().tolist())
                all_samples.extend(state[:, :3].cpu().tolist())
                data = torch.cat((state, terminated[:, None], truncated[:, None], actual, match[:, None],
                                  env.replay_upright[:, None], env.replay_position[:, :2],
                                  env.replay_yaw[:, None], env.replay_heading_error[:, None]), dim=-1)
                for i, values in enumerate(data.cpu().tolist()):
                    csv_writer.writerow([(step + 1) * env.step_dt, i, args.vx, *values])
                ages[terminated | truncated] = 0
                if video and step % 2 == 0:
                    position = env.robot.data.root_pos_w.torch[0].cpu().numpy()
                    ViewportManager.set_camera_view("/OmniverseKit_Persp",
                        eye=(position + np.array([1.8, -2.4, 1.2])).tolist(),
                        target=(position + np.array([0., 0., -.05])).tolist())
                    frame = env.render(recompute=False)
                    if frame is None:
                        raise RuntimeError("Camera returned no frame")
                    picture = Image.fromarray(frame)
                    draw = ImageDraw.Draw(picture)
                    draw.rectangle((8, 8, 900, 124), fill=(20, 20, 20))
                    draw.text((20, 14), f"{name.upper()} | WTW {args.training_stage} | {args.adapt_terrain}", fill="white", font=caption_font)
                    draw.text((20, 40), f"t={(step+1)*env.step_dt:.2f}s   command={args.vx:.2f}   vx={state[0,0]:.2f} m/s   resets={int(falls[0])}", fill="white", font=caption_font)
                    contact_text = " ".join(f"{leg}:{int(value)}" for leg, value in zip(("FL", "FR", "RL", "RR"), actual[0].tolist()))
                    draw.text((20, 66), "Ground contact  " + contact_text, fill=(150, 240, 170), font=caption_font)
                    draw.text((20, 92), f"yaw cmd={args.yaw_rate:.2f} actual={state[0,2]:.2f} rad/s  heading error={env.replay_heading_error[0]:.2f} rad", fill="white", font=caption_font)
                    writer.append_data(np.asarray(picture))
        values = np.asarray(samples, dtype=float).reshape(-1, 3)
        full = np.asarray(all_samples, dtype=float)
        result = dict(gait=name, profile=list(profile), terrain=args.adapt_terrain,
            num_envs=env.num_envs, seconds_per_env=args.steps * env.step_dt,
            vx_command=args.vx, falls_per_env=falls.tolist(), timeouts_per_env=timeouts.tolist(),
            total_falls=int(falls.sum()), survived_without_fall=float((falls == 0).float().mean()),
            mean_vx_all=float(full[:, 0].mean()), steady_samples=len(samples),
            steady_mean_vx=float(values[:, 0].mean()) if len(values) else None,
            steady_vx_rmse=float(np.sqrt(np.mean((values[:, 0] - args.vx)**2))) if len(values) else None,
            steady_abs_vy=float(np.abs(values[:, 1]).mean()) if len(values) else None,
            steady_abs_yaw_rate=float(np.abs(values[:, 2]).mean()) if len(values) else None,
            steady_mean_yaw_rate=float(values[:, 2].mean()) if len(values) else None,
            steady_yaw_rmse=float(np.sqrt(np.mean((values[:, 2] - args.yaw_rate)**2))) if len(values) else None,
            steady_vy_rmse=float(np.sqrt(np.mean((values[:, 1] - args.vy)**2))) if len(values) else None,
            steady_yaw_error_per_env=(steady_yaw_sum / steady_count.clamp_min(1.)).tolist(),
            heading_change_rad_per_env=yaw_integral.tolist(),
            max_heading_error_per_env=max_heading_error.tolist(),
            contact_match=float(np.mean(matches)) if matches else None,
            upright_within_45deg=float(np.mean(np.asarray(upright_samples) > 2**-.5)),
            inverted_fraction=float(np.mean(np.asarray(upright_samples) < 0.)),
            measured_duty=np.mean(contacts, axis=0).tolist() if contacts else None,
            video=str(video) if video else None)
        summaries.append(result)
        (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        print("GAIT_EVALUATION " + json.dumps(result), flush=True)


def run(args, directory):
    import torch
    from go2_env import GAITS, Go2Cfg, Go2Env, use_urdf

    cfg = Go2Cfg()
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.num_envs
    cfg.actuator = args.actuator
    cfg.lag = args.lag
    cfg.training = args.mode == "train"
    cfg.train_gaits = args.train_gaits
    cfg.training_stage = args.training_stage
    if cfg.training and args.training_stage == "flat-start":
        cfg.episode_length_s = 4.
    elif cfg.training and args.training_stage in ("flat-transition", "flat-stand"):
        cfg.episode_length_s = 16.
    cfg.startup_mode = args.startup_mode or "legacy"
    cfg.selector_transition_s = args.transition_seconds
    cfg.transition_method = args.transition_method
    cfg.enable_stand = args.enable_stand
    cfg.start_standing = args.start_standing
    cfg.learned_stand = cfg.training and args.training_stage == "flat-stand"
    cfg.transition_leg_length = args.transition_leg_length
    cfg.transition_max_speed = args.transition_max_speed
    cfg.transition_trace = args.transition_trace
    cfg.transition_warmup_s = args.transition_warmup_seconds
    cfg.selector_reward = args.selector_reward
    cfg.terrain_profile = args.terrain_profile
    cfg.startup_penalty_scale = args.startup_penalty_scale
    cfg.train_switches = args.train_switches
    cfg.train_stable_fraction=args.train_stable_fraction
    cfg.train_dwell=tuple(args.train_dwell)
    source_checkpoint = args.lowlevel_checkpoint if args.mode.startswith("adapt-") else args.checkpoint
    if source_checkpoint:
        saved = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
        if args.enable_stand:
            cfg.learned_stand = bool((saved.get("infos") or {}).get("learned_stand", False))
        cfg.startup_mode = args.startup_mode or (saved.get("infos") or {}).get("startup_mode", "legacy")
        cfg.yaw_feedback_gain = (saved.get("infos") or {}).get("yaw_feedback_gain", 0.)
        cfg.yaw_feedback_filter = (saved.get("infos") or {}).get("yaw_feedback_filter", "ema")
        cfg.heading_feedback_gain = (saved.get("infos") or {}).get("heading_feedback_gain", 0.)
        cfg.yaw_feedback_limit = (saved.get("infos") or {}).get("yaw_feedback_limit", 1.)
        cfg.pronk_heading_gain_scale = (saved.get("infos") or {}).get("pronk_heading_gain_scale", 1.)
        cfg.robot.init_state.pos = (*cfg.robot.init_state.pos[:2],
                                   (saved.get("infos") or {}).get("spawn_height", cfg.robot.init_state.pos[2]))
        del saved
    if args.yaw_feedback_gain is not None:
        cfg.yaw_feedback_gain = args.yaw_feedback_gain
    if args.yaw_feedback_filter is not None:
        cfg.yaw_feedback_filter = args.yaw_feedback_filter
    if args.heading_feedback_gain is not None:
        cfg.heading_feedback_gain = args.heading_feedback_gain
    if args.yaw_feedback_limit is not None:
        cfg.yaw_feedback_limit = args.yaw_feedback_limit
    if args.pronk_heading_gain_scale is not None:
        cfg.pronk_heading_gain_scale = args.pronk_heading_gain_scale
    if args.spawn_height is not None:
        cfg.robot.init_state.pos = (*cfg.robot.init_state.pos[:2], args.spawn_height)
    print(f"LOWLEVEL_CONTROL yaw_feedback_gain={cfg.yaw_feedback_gain} filter={cfg.yaw_feedback_filter} heading_gain={cfg.heading_feedback_gain} spawn_height={cfg.robot.init_state.pos[2]} stage={cfg.training_stage} learned_stand={cfg.learned_stand}", flush=True)
    if args.video_dir:
        from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg
        cfg.video_recorder = VideoRecorderCfg(window_width=960, window_height=540)
        cfg.viewer.eye = (2.4, -3.2, 2.)
        cfg.viewer.lookat = (0., 0., .4)
        cfg.grid_floor_visual = True
    use_urdf(cfg, args.urdf, directory, args.collision_only)
    adaptive = args.mode.startswith("adapt-")
    use_profiles = adaptive or args.gait not in GAITS or (cfg.training and args.train_gaits == "six")
    profile = ADAPT_GAITS[args.gait] if use_profiles else (args.frequency, *GAITS[args.gait], args.duty)
    commands = [args.vx, args.vy, args.yaw_rate, 0., *profile, .08, 0., 0., .25, .40, 0.]
    motor = torch.jit.load(str(args.motor_file), map_location=args.device).eval() if args.actuator == "network" else None
    if args.adapt_terrain == "rough":
        from gait_adaptation import configure_adapt_terrain
        configure_adapt_terrain(cfg, args.seed)
    if adaptive:
        from gait_adaptation import AdaptationEnv
        env = AdaptationEnv(cfg, commands, motor, randomize_commands=args.mode == "adapt-train",
                            render_mode="rgb_array" if args.video_dir else None)
    else:
        env = Go2Env(cfg, commands, motor, render_mode="rgb_array" if args.video_dir else None)
    try:
        if args.terrain_column is not None:
            env.terrain.env_origins[:] = env.terrain.terrain_origins[args.terrain_level, args.terrain_column]
            env.terrain.terrain_levels.fill_(args.terrain_level)
            env.terrain.terrain_types.fill_(args.terrain_column)
        elif args.terrain_profile == "challenging" and args.mode == "adapt-play" and args.adapt_terrain == "rough":
            env.terrain.env_origins[:] = env.terrain.terrain_origins[args.terrain_level, env.terrain.terrain_types]
            env.terrain.terrain_levels.fill_(args.terrain_level)
        if adaptive:
            from gait_adaptation import GaitSelectorEnv, play_selector
            selector = GaitSelectorEnv(env, frozen_wtw(args), tuple(ADAPT_GAITS).index(args.gait), args.gait_hold_steps)
            selector.pair_dwell_times = args.pair_dwell_times
            if args.mode == "adapt-train":
                output = args.output or Path("runs/isaaclab/go2_adapt") / datetime.now().strftime("%Y%m%d-%H%M%S")
                output.mkdir(parents=True, exist_ok=True)
                runner = runner_for(selector, args, output, selector=True)
                runner.save(str(output / "initial.pt"))
                import json
                (output / "training_config.json").write_text(json.dumps({
                    **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                    "effective_yaw_feedback_gain": cfg.yaw_feedback_gain,
                    "effective_yaw_feedback_filter": cfg.yaw_feedback_filter,
                    "effective_heading_feedback_gain": cfg.heading_feedback_gain,
                    "effective_spawn_height": cfg.robot.init_state.pos[2],
                    "effective_pronk_heading_gain_scale": cfg.pronk_heading_gain_scale,
                    "effective_yaw_feedback_limit": cfg.yaw_feedback_limit,
                }, indent=2) + "\n")
                runner.learn(num_learning_iterations=args.iterations)
                runner.save(str(output / "latest.pt"))
                print(f"gait selector checkpoint: {output / 'latest.pt'}", flush=True)
            else:
                if args.selector_baseline == "trained":
                    policy = runner_for(selector, args, selector=True).get_inference_policy(device=args.device)
                elif args.selector_baseline == "trot":
                    policy = lambda obs: torch.zeros(env.num_envs, 1, device=args.device)
                elif args.selector_baseline == "run":
                    policy = lambda obs: torch.ones(env.num_envs, 1, device=args.device)
                elif args.selector_baseline == "stop-start":
                    def policy(obs):
                        stopped = (env.commands[:, :2].norm(dim=-1) < .05) & (env.commands[:, 2].abs() < .08)
                        return (stopped.long() * selector.action_names.index("stand"))[:, None]
                elif args.selector_baseline in ADAPT_GAITS:
                    index = tuple(ADAPT_GAITS).index(args.selector_baseline)
                    policy = lambda obs: torch.full((env.num_envs, 1), index, device=args.device)
                elif args.selector_baseline == "cycle":
                    policy = lambda obs: torch.full((env.num_envs, 1),
                        (selector.low_step_count // 100) % len(ADAPT_GAITS), device=args.device)
                elif args.selector_baseline == "pairs":
                    indices = torch.arange(env.num_envs, device=args.device)
                    sources = (indices // 5) % len(ADAPT_GAITS)
                    targets = indices % 5
                    targets = targets + (targets >= sources).long()
                    if args.pair_source:
                        sources.fill_(tuple(ADAPT_GAITS).index(args.pair_source))
                        targets.fill_(tuple(ADAPT_GAITS).index(args.pair_target))
                    dwell = env.commands.new_tensor(args.pair_dwell_times)[(indices // 30) % len(args.pair_dwell_times)]
                    dwell_steps = (dwell/env.step_dt).round().long()
                    def pair_index():
                        index = selector.low_step_count // dwell_steps
                        return index.clamp(max=args.pair_max_switches) if args.pair_max_switches else index
                    policy = lambda obs: torch.where(pair_index() % 2 == 0,
                                                     sources, targets)[:, None]
                else:
                    policy = lambda obs: torch.randint(len(selector.action_names), (env.num_envs, 1), device=args.device)
                output = args.output or Path("runs/isaaclab/go2_adapt_replay.csv")
                play_selector(selector, policy, args.steps, output, video_dir=args.video_dir,
                              vx_schedule=args.vx_schedule, speed_segment_seconds=args.speed_segment_seconds,
                              lateral_impulse=args.lateral_impulse)
        elif cfg.training:
            output = args.output or Path("runs/isaaclab/go2_train") / datetime.now().strftime("%Y%m%d-%H%M%S")
            output.mkdir(parents=True, exist_ok=True)
            runner = runner_for(env, args, output)
            checkpoint_infos={"training_stage": args.training_stage,
                                                         "startup_mode": cfg.startup_mode,
                                                         "yaw_feedback_gain": cfg.yaw_feedback_gain,
                                                         "yaw_feedback_filter": cfg.yaw_feedback_filter,
                                                         "heading_feedback_gain": cfg.heading_feedback_gain,
                                                         "yaw_feedback_limit": cfg.yaw_feedback_limit,
                                                         "pronk_heading_gain_scale": cfg.pronk_heading_gain_scale,
                                                         "spawn_height": cfg.robot.init_state.pos[2],
                                                         "transition_method":cfg.transition_method,
                                                         "learned_stand":cfg.learned_stand,
                                                         "train_switches":cfg.train_switches}
            runner.save(str(output / "initial.pt"), infos=checkpoint_infos)
            import json
            (output / "training_config.json").write_text(json.dumps({
                **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                "effective_ground_contact_only": cfg.ground_contact_only,
                "effective_yaw_feedback_gain": cfg.yaw_feedback_gain,
                "effective_yaw_feedback_filter": cfg.yaw_feedback_filter,
                "effective_heading_feedback_gain": cfg.heading_feedback_gain,
                "effective_yaw_feedback_limit": cfg.yaw_feedback_limit,
                "effective_spawn_height": cfg.robot.init_state.pos[2],
                "effective_learned_stand": cfg.learned_stand,
                "effective_pronk_heading_gain_scale": cfg.pronk_heading_gain_scale,
            }, indent=2, default=str) + "\n")
            runner.learn(num_learning_iterations=args.iterations,
                         init_at_random_ep_len=args.training_stage not in ('flat-transition', 'flat-stand'))
            runner.save(str(output / "latest.pt"), infos=checkpoint_infos)
            if env.transition_curriculum is not None:
                (output/'transition_sampling.json').write_text(json.dumps(env.transition_curriculum.statistics(),indent=2)+'\n')
            print(f"go2 PPO baseline checkpoint: {output / 'latest.pt'}", flush=True)
        else:
            if args.gait_suite or args.video_dir:
                evaluate_gaits(env, args)
            else:
                play(env, args)
    finally:
        env.close()


def main():
    args, launcher = parse_args()
    app = launcher(args).app
    try:
        with TemporaryDirectory(prefix="walk-these-ways-go2-") as directory:
            run(args, Path(directory))
    except Exception:
        traceback.print_exc()
        app.close(exit_code=1)
        raise SystemExit(1)
    else:
        app.close()


if __name__ == "__main__":
    main()
