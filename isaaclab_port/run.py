"""Replay released Go2 policy or train an Isaac Lab PPO baseline."""
import argparse
import csv
import math
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from gait_profiles import ADAPT_GAITS, PAPER_FREQUENCY_GAITS, TROT_RUN_THRESHOLD, WTW_FOUR_GAITS, WTW_SEVEN_GAITS
import traceback

ROOT = Path(__file__).resolve().parents[1]
PRETRAIN = ROOT / "runs/gait-conditioned-agility/pretrain-go2/train/142238.667503/checkpoints"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("play", "train", "adapt-train", "adapt-play"), default="play")
    parser.add_argument("--selector-checkpoint", type=Path, help="Resume or replay a gait selector.")
    parser.add_argument("--selector-init", choices=("random", "learning-to-adapt"), default="random",
                        help="Initialize from the released gait selector on the configured Go2 actions.")
    parser.add_argument("--selector-gaits", choices=("full", "trot-run", "wtw-seven", "wtw-four"), default="full",
                        help="wtw-four selects Trot, Run, Pronk and Limp.")
    parser.add_argument("--selector-profile", choices=("legacy", "paper66"), default="legacy",
                        help="Use the paper's 66 observations and the Go2 paper-frequency gait commands.")
    parser.add_argument("--selector-save-interval", type=int,
                        help="Save selector checkpoints at this many completed PPO updates.")
    parser.add_argument("--selector-rollout-steps", type=int,
                        help="Override steps per environment per high-level PPO update.")
    parser.add_argument("--lowlevel-checkpoint", type=Path, help="Freeze a validated WTW checkpoint in selector modes.")
    parser.add_argument("--lowlevel-hz", type=int, choices=(50, 500), default=50,
                        help="Locomotion actor frequency. The 500 Hz configuration uses 1 kHz physics.")
    parser.add_argument("--lowlevel-paper-gaits", action="store_true",
                        help="Use the paper-frequency Trot/Run profiles in low-level training or playback.")
    parser.add_argument("--wtw-paper-config", action="store_true",
                        help="Use the Walk These Ways paper rollout and velocity curriculum settings.")
    parser.add_argument("--lowlevel-vx-max", type=float, default=1.2,
                        help="Maximum forward command for flat-stage locomotion training.")
    parser.add_argument("--lowlevel-vx-min", type=float, default=.5,
                        help="Minimum forward command for flat-stage locomotion training.")
    parser.add_argument("--lowlevel-rollout-steps", type=int,
                        help="Override the number of steps per environment per locomotion PPO update.")
    parser.add_argument("--lowlevel-save-interval", type=int,
                        help="Save the locomotion checkpoint after this many completed PPO updates.")
    parser.add_argument("--selector-baseline", choices=("trained", "learning-to-adapt", "trot", "run", "random", "cycle", "pairs", "stop-start", *ADAPT_GAITS), default="trained",
                        help="Gait selector or scripted baseline used in adapt-play.")
    parser.add_argument("--lta-policy-dir", type=Path, default=ROOT.parent / "learning_to_adapt/policies/pi_gs",
                        help="Directory containing the released full.pt, mean.csv and var.csv.")
    parser.add_argument("--lta-selection", choices=("sample", "argmax"), default="sample",
                        help="Sample the released categorical policy or pick its largest logit.")
    parser.add_argument("--gait-hold-steps", type=int,
                        help="Number of simulation control steps per selector decision.")
    parser.add_argument("--selector-hz", type=int, choices=(5, 10, 50, 100),
                        help="Selector decision rate, independent of --lowlevel-hz.")
    parser.add_argument("--selector-cooldown-seconds", type=float, default=0.,
                        help="Minimum delay after an accepted gait change before another gait can be selected.")
    parser.add_argument("--adapt-terrain", "--terrain", dest="adapt_terrain", choices=("flat", "rough"), default="flat",
                        help="Terrain for low-level and selector training/playback.")
    parser.add_argument("--terrain-column", type=int, choices=range(6), help="Fixed mixed-terrain column for single-robot playback.")
    parser.add_argument("--terrain-level", type=int, choices=range(4), default=1)
    parser.add_argument("--train-gaits", choices=("original", "six", "trot-run", "wtw-seven"), default="original",
                        help="Gait command sampling in low-level training.")
    parser.add_argument("--training-stage", choices=("legacy", "flat-stage1", "flat-heading", "flat-start", "flat-transition", "flat-stand", "wtw-fixed"), default="legacy")
    parser.add_argument("--lowlevel-init", choices=("random", "pretrained"), default="random",
                        help="Initialize the trainable actor from the released WTW networks.")
    parser.add_argument("--lowlevel-observation", choices=("wtw", "wtw73", "paper69", "wtw-paper69"),
                        help="Locomotion input profile. Inherits the profile from a checkpoint when omitted.")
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
    parser.add_argument("--enable-stand", action="store_true", help="Add Stand as a selectable action using the standing controller.")
    parser.add_argument("--selector-rule-pd-stand", action="store_true",
                        help="Use rule-based PD at zero command outside the four-gait policy.")
    parser.add_argument("--start-standing", action="store_true", help="Start zero-speed evaluation in Stand.")
    parser.add_argument("--lateral-impulse", type=float, nargs=2, metavar=("TIME_S", "DELTA_V_M_S"),
                        help="Add a one-time lateral base velocity in adapt-play, alternating direction by environment.")
    parser.add_argument("--transition-leg-length", type=float, default=.426)
    parser.add_argument("--transition-max-speed", type=float, default=2.5)
    parser.add_argument("--transition-trace", action="store_true", help="Write per-step transition telemetry beside the replay CSV.")
    parser.add_argument("--transition-warmup-seconds", type=float, default=0., help="Use the fixed scheduler first for matched-state comparisons.")
    parser.add_argument("--selector-gait-dwell-cycles", type=float, default=0.,
                        help="Hold the new gait for this many cycles after TFGait finishes a switch.")
    parser.add_argument("--pair-dwell-times", type=float, nargs="+", default=[4.],
                        help="Per-group dwell times for pairs baseline; each group contains all 30 ordered pairs.")
    parser.add_argument("--pair-max-switches", type=int, default=0, help="Stop alternating after this many hot switches (0: unlimited).")
    parser.add_argument("--pair-source", choices=tuple(ADAPT_GAITS))
    parser.add_argument("--pair-target", choices=tuple(ADAPT_GAITS))
    parser.add_argument("--terrain-profile", choices=("standard", "challenging", "paper-fractal", "flat-fractal"), default="standard")
    parser.add_argument("--selector-reward", choices=("paper", "paper-v3", "paper-v4", "fixed-metrics", "fixed-power", "fixed-power-v8", "legacy", "balanced", "physical", "v8", "v8-run", "v8-weighted", "v9-flat"),
                        help="Selector objective. fixed-power uses squared tracking error and mass-normalized power.")
    parser.add_argument("--selector-paper-contact-weight", type=float, default=0.,
                        help="Add a gait-independent low-speed contact error cost to the paper reward.")
    parser.add_argument("--selector-paper-low-speed-tracking-weight", type=float, default=0.,
                        help="Add a bounded low-speed forward tracking cost to the paper reward.")
    parser.add_argument("--selector-pause-transition-reward", action="store_true",
                        help="Pause continuous v8-run rewards during gait transitions. Keep switch and fall costs.")
    parser.add_argument("--selector-zero-to-two", action="store_true",
                        help="Use the 0–2 m/s selector curriculum and allow positive replay commands below .5 m/s.")
    parser.add_argument("--selector-v8-curriculum", action="store_true",
                        help="Use the v8 command sequences and transition-aware actor with the selected reward.")
    parser.add_argument("--selector-stand-mismatch-weight", type=float, default=0.,
                        help="Per-second fixed-power penalty for Stand requests that disagree with exact zero commands.")
    parser.add_argument("--selector-forward-weight", type=float,
                        help="Override the forward velocity tracking weight for paper-v3.")
    parser.add_argument("--selector-high-speed-curriculum", action="store_true",
                        help="Use the paper-v3 speed curriculum with extra commands between 1.8 and 2.2 m/s.")
    parser.add_argument("--selector-diagnostics", action="store_true",
                        help="Log high-speed gait requests in training or run a matched gait comparison in playback.")
    parser.add_argument("--selector-entropy-coef", type=float, default=.01)
    parser.add_argument("--startup-penalty-scale", type=float, default=1.)
    parser.add_argument("--train-switches", action="store_true", help="Train low-level hot gait changes every two seconds.")
    parser.add_argument("--train-stable-fraction",type=float,default=.25)
    parser.add_argument("--train-speed-transition-fraction", type=float, default=0.,
                        help="Fraction of flat-transition or flat-stand episodes focusing on Trot/Run and forward speed changes.")
    parser.add_argument("--train-speed-transition-profile", choices=("balanced", "endpoint"), default="balanced",
                        help="Include sustained high-speed Run and near-stop starts in the endpoint profile.")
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
    parser.add_argument("--lag", type=int, help="Actuator target delay in physics steps.")
    parser.add_argument("--domain-randomization", choices=("off", "train", "stress"), default="off",
                        help="Randomize locomotion training or replay with fixed low-friction and load changes.")
    parser.add_argument("--actuator", choices=("network", "pd"),
                        help="Use the released 200 Hz actuator network or a PD actuator.")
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
    adaptive = args.mode.startswith("adapt-")
    if adaptive and args.lowlevel_paper_gaits:
        parser.error("Use --selector-profile paper66 to select paper-frequency gaits in adaptation modes.")
    released_selector = args.selector_baseline == "learning-to-adapt"
    lta_initialized = args.selector_init == "learning-to-adapt"
    paper_four = args.selector_profile == "paper66" and args.selector_gaits == "wtw-four"
    if args.selector_gaits == "trot-run" and (not adaptive or args.enable_stand or released_selector
            or lta_initialized or args.selector_profile != "paper66" or args.transition_method == "fixed"
            or args.gait not in ("trotting", "running")
            or args.selector_baseline not in ("trained", "trot", "run", "trotting", "running", "random")):
        parser.error("The trot-run selector requires paper66, a smooth scheduler, and Trot/Run gait profiles only.")
    if lta_initialized and (not adaptive or args.selector_baseline != "trained"
                            or args.selector_profile != "paper66" or (not args.enable_stand and not paper_four)):
        parser.error("--selector-init learning-to-adapt requires a trained selector with paper66 and either Stand or wtw-four.")
    if args.actuator is None:
        args.actuator = "pd" if args.lowlevel_hz == 500 and args.lowlevel_init == "random" else "network"
    if args.lag is None:
        args.lag = 30 if args.lowlevel_hz == 500 and args.actuator == "network" else 6
    if args.lowlevel_hz == 500 and args.mode != "train" and not (args.checkpoint or args.lowlevel_checkpoint):
        parser.error("500 Hz replay and adaptation require a trained 500 Hz locomotion checkpoint.")
    if args.lowlevel_hz == 500 and args.mode == "train" and args.lowlevel_save_interval is None:
        args.lowlevel_save_interval = 2000
    if not (0. <= args.lowlevel_vx_min < args.lowlevel_vx_max <= (3. if args.wtw_paper_config else 2.5)):
        parser.error("Require finite low-level speed bounds within the training profile's speed limit.")
    if args.lowlevel_rollout_steps is not None and (args.mode != "train" or args.lowlevel_rollout_steps < 1):
        parser.error("--lowlevel-rollout-steps requires train and at least one step.")
    control_hz = max(args.lowlevel_hz, args.selector_hz or 0)
    if released_selector and (args.mode != "adapt-play" or not args.enable_stand or args.selector_checkpoint):
        parser.error("learning-to-adapt requires adapt-play with --enable-stand and --lta-policy-dir.")
    if args.selector_hz is not None:
        if not adaptive or args.gait_hold_steps is not None:
            parser.error("--selector-hz requires an adaptation mode and is exclusive with --gait-hold-steps.")
        args.gait_hold_steps = control_hz // args.selector_hz
    elif args.gait_hold_steps is None:
        args.gait_hold_steps = control_hz // (50 if released_selector else 5)
    if args.gait_hold_steps < 1:
        parser.error("--gait-hold-steps must be positive.")
    if args.selector_reward is None:
        args.selector_reward = "paper" if args.enable_stand or args.selector_rule_pd_stand else "legacy"
    low_speed_weights = (args.selector_paper_contact_weight, args.selector_paper_low_speed_tracking_weight)
    if (any(not math.isfinite(weight) or weight < 0. for weight in low_speed_weights)
            or (any(low_speed_weights) and (not adaptive or args.selector_reward != "paper"))):
        parser.error("Low-speed contact and tracking weights must be nonnegative and require the paper selector reward.")
    if args.selector_gaits in ("wtw-seven", "wtw-four") and (
            not adaptive or released_selector or (args.selector_profile != "legacy" and not paper_four)
            or (args.enable_stand and not paper_four)):
        parser.error("WTW gait sets use native observations or the four-gait paper66 warm start.")
    if args.selector_gaits == "wtw-four":
        requested = (args.gait, args.pair_source, args.pair_target)
        if any(name and name not in WTW_FOUR_GAITS for name in requested) or (
                args.selector_baseline in ADAPT_GAITS and args.selector_baseline not in WTW_FOUR_GAITS):
            parser.error("wtw-four supports Trot, Run, Pronk and Limp.")
    args.selector_v8_curriculum |= args.selector_reward in ("v8", "v8-run", "v8-weighted", "v9-flat")
    if not math.isfinite(args.selector_cooldown_seconds) or args.selector_cooldown_seconds < 0.:
        parser.error("--selector-cooldown-seconds must be finite and nonnegative.")
    if args.selector_cooldown_seconds and (
            not adaptive or not args.selector_v8_curriculum or args.transition_method != "tfgait"):
        parser.error("Selector cooldown requires an adaptive TFGait run with transition masking.")
    if args.selector_reward == "v9-flat" and (
            args.mode != "adapt-train" or args.adapt_terrain != "flat" or args.selector_profile != "paper66"
            or args.selector_gaits != "wtw-four" or not args.enable_stand or not lta_initialized
            or args.selector_hz != 10 or abs(args.selector_cooldown_seconds - .5) > 1e-6):
        parser.error("v9-flat requires adapt-train, flat terrain, paper66 wtw-four plus Stand, Learning-to-Adapt initialization, 10 Hz decisions, and a 0.5 s cooldown.")
    if args.selector_pause_transition_reward and args.selector_reward != "v8-run":
        parser.error("--selector-pause-transition-reward requires --selector-reward v8-run.")
    if not math.isfinite(args.selector_gait_dwell_cycles) or args.selector_gait_dwell_cycles < 0:
        parser.error("--selector-gait-dwell-cycles must be finite and nonnegative.")
    if args.selector_gait_dwell_cycles and (
            not args.selector_v8_curriculum or args.selector_gaits != "wtw-four" or args.transition_warmup_seconds):
        parser.error("Gait dwell uses the four-gait v8 selector without transition warm-up.")
    if paper_four and not args.selector_v8_curriculum:
        parser.error("The four-gait paper66 selector uses the v8 curriculum.")
    if args.selector_v8_curriculum and (
            not adaptive or args.transition_method != "tfgait" or args.selector_gaits not in ("wtw-seven", "wtw-four")
            or args.terrain_profile == "paper-fractal" or args.selector_zero_to_two):
        parser.error("The v8 experiment uses TFGait, a WTW movement gait set, and its own speed curriculum.")
    if not math.isfinite(args.transition_seconds) or args.transition_seconds < .1:
        parser.error("--transition-seconds must be at least 0.1.")
    if any(not math.isfinite(v) or v <= 0 for v in (args.transition_leg_length, args.transition_max_speed)):
        parser.error("Transition leg length and maximum speed must be finite and positive.")
    decision_dt = args.gait_hold_steps / control_hz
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
    if args.selector_rule_pd_stand and (not adaptive or not paper_four or args.enable_stand or args.selector_reward != "paper"
                                       or args.transition_warmup_seconds or args.gait != "trotting"):
        parser.error("Rule PD Stand requires the four-gait paper66 selector with paper reward and Trot boot.")
    has_stand = args.enable_stand or args.selector_rule_pd_stand
    if args.selector_baseline == "stop-start" and (not args.enable_stand or args.mode != "adapt-play"):
        parser.error("stop-start requires adapt-play with --enable-stand.")
    if not math.isfinite(args.selector_entropy_coef) or args.selector_entropy_coef < 0:
        parser.error("--selector-entropy-coef must be finite and nonnegative.")
    if not math.isfinite(args.startup_penalty_scale) or args.startup_penalty_scale <= 0:
        parser.error("--startup-penalty-scale must be finite and positive.")
    if not math.isfinite(args.train_stable_fraction) or not 0<=args.train_stable_fraction<=1:
        parser.error("--train-stable-fraction must be in [0,1].")
    if not 0. <= args.train_speed_transition_fraction <= 1.:
        parser.error("--train-speed-transition-fraction must be in [0,1].")
    if args.train_speed_transition_fraction and (args.mode != "train"
            or args.training_stage not in ("flat-transition", "flat-stand")
            or args.lowlevel_vx_min > .45 or args.lowlevel_vx_max < 2.):
        parser.error("Focused speed transitions require flat-transition or flat-stand training with speeds covering 0.45–2.0 m/s.")
    if args.train_speed_transition_profile == "endpoint" and (not args.train_speed_transition_fraction
            or args.lowlevel_vx_min > .03):
        parser.error("Endpoint sampling requires a nonzero focus fraction and a speed range starting at or below 0.03 m/s.")
    if args.train_gaits == "trot-run" and (
        args.mode != "train" or args.training_stage != "flat-transition" or args.train_speed_transition_fraction
        or args.gait not in ("trotting", "running")
        or not args.lowlevel_vx_min < TROT_RUN_THRESHOLD < args.lowlevel_vx_max
    ):
        parser.error("Trot/Run speed bands require flat-transition training, a Trot/Run initial profile, "
                     "bounds spanning 1.5 m/s and no additional focused curriculum.")
    if args.training_stage == "wtw-fixed" or args.train_gaits == "wtw-seven":
        valid_wtw_terrain = args.adapt_terrain == "flat" or (
            args.adapt_terrain == "rough" and args.terrain_profile == "flat-fractal"
        )
        if (args.training_stage != "wtw-fixed" or args.train_gaits != "wtw-seven" or args.mode != "train"
                or args.train_switches or args.lowlevel_hz != 50 or args.domain_randomization != "train"
                or not valid_wtw_terrain or args.lowlevel_observation not in (None, "wtw")):
            parser.error("The seven-gait WTW curriculum requires 50 Hz training with domain randomization and fixed gaits; use flat or the flat-fractal mix terrain.")
    if args.wtw_paper_config:
        if args.training_stage != "wtw-fixed" or args.lowlevel_rollout_steps not in (None, 21):
            parser.error("The WTW paper configuration requires wtw-fixed training and 21 rollout steps.")
        args.lowlevel_vx_max = 3.
        args.lowlevel_rollout_steps = 21
    if any(not math.isfinite(v) for v in args.train_dwell) or not 1.2<args.train_dwell[0]<=args.train_dwell[1]:
        parser.error("Require 1.2 < minimum training dwell <= maximum dwell.")
    if args.training_stage in ("flat-transition", "flat-stand") and args.mode == "train" and (
            not args.train_switches or args.train_gaits == "original" or args.transition_method == "fixed"):
        parser.error("Flat transition training requires --train-switches, a gait curriculum and BGS/TFGait.")
    if args.training_stage == "flat-stand" and args.mode != "train":
        parser.error("Use a trained flat-stand checkpoint with --mode adapt-play --enable-stand for standing evaluation.")
    if not 1.2 <= args.eval_vx_ceiling <= 2.5:
        parser.error("--eval-vx-ceiling must be between 1.2 and 2.5 m/s.")
    if args.eval_vx_ceiling > 1.2 and (args.mode != "adapt-play" or args.vx_schedule is None):
        parser.error("A higher --eval-vx-ceiling requires a scripted adapt-play --vx-schedule.")
    if args.vx_schedule is not None:
        if args.mode != "adapt-play":
            parser.error("--vx-schedule requires adapt-play.")
        minimum = 0. if args.selector_zero_to_two or args.selector_v8_curriculum else .5
        if any(not math.isfinite(v) or not (
            has_stand if v == 0. else minimum <= v <= args.eval_vx_ceiling
        ) for v in args.vx_schedule):
            parser.error(f"Use scheduled moving speeds within {minimum}–{args.eval_vx_ceiling} m/s, or enable Stand for zero.")
        if not math.isfinite(args.speed_segment_seconds) or args.speed_segment_seconds < decision_dt:
            parser.error("Speed segments must last at least one selector decision.")
        args.vx = args.vx_schedule[0]
    if args.start_standing and (args.mode != "adapt-play" or not has_stand or
                                any((args.vx, args.vy, args.yaw_rate)) or not args.lowlevel_checkpoint):
        parser.error("--start-standing requires adapt-play, Stand, a checkpoint and a zero initial command.")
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
    if args.terrain_profile == "paper-fractal" and (
        not adaptive or (args.mode == "adapt-train" and args.adapt_terrain != "rough")
    ):
        parser.error("The paper-fractal profile is for adaptation, using --terrain rough in training.")
    if args.terrain_profile == "flat-fractal" and (args.mode != "train" or args.adapt_terrain != "rough"):
        parser.error("The flat-fractal terrain profile requires low-level --mode train with --terrain rough.")
    if ((args.domain_randomization == "train" and args.mode != "train") or
            (args.domain_randomization == "stress" and args.mode.endswith("train"))):
        parser.error("Use train domain randomization for low-level training or stress for replay.")
    if args.selector_profile == "paper66" and (
            not adaptive or (not args.enable_stand and args.selector_gaits != "trot-run" and not paper_four)):
        parser.error("paper66 requires Stand or a supported movement-only selector.")
    if args.selector_forward_weight is not None and (
        not adaptive or args.selector_reward != "paper-v3" or
        not math.isfinite(args.selector_forward_weight) or args.selector_forward_weight <= 0.
    ):
        parser.error("--selector-forward-weight requires paper-v3 in an adaptation mode and a positive weight.")
    axis_rewards = ("paper-v3", "paper-v4", "fixed-metrics")
    if args.selector_zero_to_two and (not adaptive or args.selector_high_speed_curriculum or args.selector_reward == "paper-v4"):
        parser.error("--selector-zero-to-two requires adaptation and a single speed curriculum.")
    weight = args.selector_stand_mismatch_weight
    if not math.isfinite(weight) or weight < 0. or (
        weight and (not adaptive or not args.enable_stand or args.selector_reward != "fixed-power")
    ):
        parser.error("--selector-stand-mismatch-weight requires a nonnegative weight and fixed-power with Stand.")
    if args.selector_high_speed_curriculum and (args.mode != "adapt-train" or args.selector_reward not in axis_rewards):
        parser.error("--selector-high-speed-curriculum requires adapt-train with an axis-wise selector reward.")
    if args.selector_high_speed_curriculum and args.terrain_profile == "paper-fractal" and args.selector_reward == "paper-v3":
        parser.error("The paper-fractal scenario uses the paper's command distribution with paper-v3.")
    if args.selector_diagnostics:
        if (not adaptive or args.selector_profile != "paper66"
                or args.selector_reward not in (*axis_rewards, "fixed-power", "fixed-power-v8")
                or (args.mode == "adapt-play" and args.selector_reward not in axis_rewards)):
            parser.error("--selector-diagnostics requires an adaptation mode with paper66 and an axis-wise selector reward.")
        if args.mode == "adapt-play":
            steps_per_segment = round(args.speed_segment_seconds / decision_dt)
            if (args.selector_baseline != "trained" or not args.vx_schedule or len(args.vx_schedule) < 2
                    or args.vx_schedule[-1] < 1.8 or steps_per_segment < 2
                    or abs(steps_per_segment * decision_dt - args.speed_segment_seconds) > 1e-6
                    or args.steps != len(args.vx_schedule) * steps_per_segment or args.video_dir or args.lateral_impulse):
                parser.error("Diagnostic playback requires a trained selector with full speed segments ending at 1.8 m/s or higher.")
            args.transition_trace = True
    if args.selector_save_interval is not None and (args.mode != "adapt-train" or args.selector_save_interval < 1):
        parser.error("--selector-save-interval requires adapt-train and a positive interval.")
    if args.selector_rollout_steps is not None and (args.mode != "adapt-train" or args.selector_rollout_steps < 1):
        parser.error("--selector-rollout-steps requires adapt-train and a positive number of steps.")
    if args.lowlevel_save_interval is not None and (args.mode != "train" or args.lowlevel_save_interval < 1):
        parser.error("--lowlevel-save-interval requires train and a positive interval.")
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
    if args.lowlevel_observation == 'paper69' and args.lowlevel_init == 'pretrained':
        parser.error("The WTW pretrained actor takes a 2100-D history. For paper69 use random initialization or a paper69 checkpoint.")
    if args.lowlevel_observation in ('wtw73', 'wtw-paper69') and args.lowlevel_init != 'pretrained' and not (
            args.checkpoint or args.lowlevel_checkpoint):
        parser.error(f"{args.lowlevel_observation} requires WTW pretrained initialization or a matching checkpoint.")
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
    if released_selector or (lta_initialized and not args.selector_checkpoint):
        files.extend(args.lta_policy_dir / name for name in ("full.pt", "mean.csv", "var.csv"))
    if args.selector_checkpoint:
        files.append(args.selector_checkpoint)
    if args.lowlevel_checkpoint:
        files.append(args.lowlevel_checkpoint)
    if args.actuator == "network":
        files.append(args.motor_file)
    if args.checkpoint:
        files.append(args.checkpoint)
    if ((not args.checkpoint and args.mode == "play") or args.lowlevel_init == "pretrained"
            or (adaptive and (args.lowlevel_hz == 50 or not args.lowlevel_checkpoint))):
        files.extend(args.checkpoints / file for file in ("body_latest.jit", "adaptation_module_latest.jit"))
    for file in files:
        if not file.is_file():
            parser.error(f"Missing model or checkpoint file: {file}")
    return args, AppLauncher


def runner_for(env, args, log_dir=None, selector=False):
    import torch
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    interval = args.selector_save_interval if selector else args.lowlevel_save_interval
    lta_initialized = selector and args.selector_init == "learning-to-adapt"
    paper_four = selector and args.selector_profile == "paper66" and args.selector_gaits == "wtw-four"
    paper_scenario = selector and args.terrain_profile == "paper-fractal"
    rollout_steps = 400 if paper_scenario else (240 if not selector and args.lowlevel_hz == 500 else 24)
    if selector and args.selector_rollout_steps is not None:
        rollout_steps = args.selector_rollout_steps
    if not selector and args.lowlevel_rollout_steps is not None:
        rollout_steps = args.lowlevel_rollout_steps
    time_scale = 50 / args.lowlevel_hz if not selector else 1.
    v8 = selector and args.selector_v8_curriculum
    if v8:
        time_scale = env.hold_steps * env.unwrapped.step_dt / .2
    selector_mini_batches = 32 if paper_four and env.num_envs >= 2048 else 16

    class PeriodicCheckpointRunner(OnPolicyRunner):
        checkpoint_infos = None

        def save(self, path, infos=None):
            completed = self.current_learning_iteration + 1
            path = Path(path)
            if path.stem.startswith("model_"):
                if completed % interval:
                    return
                path = path.with_name(f"model_{completed}.pt")
            infos = {**(self.checkpoint_infos or {}), **(infos or {})}
            if path.name != "initial.pt":
                infos["completed_updates"] = completed
            super().save(str(path), infos)

    settings = RslRlOnPolicyRunnerCfg(
        experiment_name="go2_clock", num_steps_per_env=rollout_steps, max_iterations=args.iterations,
        # RSL-RL tests its zero-based index. Apply the requested interval to completed updates instead.
        save_interval=1 if interval else 100,
        obs_groups={"actor": ["policy"], "critic": ["policy"]},
        actor=RslRlMLPModelCfg(
            hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=.5),
        ),
        critic=RslRlMLPModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=False),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1., use_clipped_value_loss=True, clip_param=.2, entropy_coef=.01, num_learning_epochs=4,
            num_mini_batches=selector_mini_batches if v8 and time_scale < 1. else 4,
            learning_rate=5e-4 if paper_scenario else 3e-4, schedule="fixed",
            gamma=.99**time_scale, lam=.95**time_scale,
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
        if not args.enable_stand:
            settings_dict["actor"]["distribution_cfg"]["gait_count"] = len(env.action_names)
        settings_dict["actor"]["obs_normalization"] = True
        settings_dict["critic"]["obs_normalization"] = True
        if lta_initialized:
            settings_dict["actor"].update(activation="tanh", obs_normalization=False)
        if v8:
            settings_dict["actor"]["class_name"] = "gait_adaptation:TransitionMaskedGaitActor"
        if args.selector_gaits == "trot-run":
            settings_dict["actor"].update(class_name="gait_adaptation:TransitionMaskedGaitActor",
                distribution_cfg={"class_name": "gait_adaptation:GaitCategorical", "gait_count": 2})
        if paper_four:
            from learning_to_adapt_selector import ACTION_NAMES

            settings_dict["actor"].update(class_name="gait_adaptation:ReleasedTransitionMaskedGaitActor",
                activation="tanh",
                action_names=list(env.action_names),
                distribution_cfg={"class_name": "gait_adaptation:GaitCategorical", "gait_count": len(ACTION_NAMES)})
            settings_dict["critic"].update(hidden_dims=[512, 256, 128], activation="tanh")
    warmstart = args.lowlevel_init == "pretrained" and not selector
    if args.checkpoint and not selector:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        warmstart = "mlp.adaptation.0.weight" in state["actor_state_dict"]
        del state
    if not selector and args.lowlevel_observation == 'paper69':
        from paper_locomotion import PAPER_LOCOMOTION_ACTIVATION, PAPER_LOCOMOTION_HIDDEN

        settings_dict['actor'].update(hidden_dims=list(PAPER_LOCOMOTION_HIDDEN),
                                      activation=PAPER_LOCOMOTION_ACTIVATION, obs_normalization=True)
        settings_dict['critic']['obs_normalization'] = True
    wtw_fixed = not selector and args.training_stage == "wtw-fixed"
    if wtw_fixed:
        settings_dict["obs_groups"]["critic"] = ["policy", "privileged"]
        settings_dict["actor"].update(class_name="wtw_actor:WtwActor",
                                      checkpoint_dir=str(args.checkpoints) if args.lowlevel_init == "pretrained" else None)
        settings_dict["actor"]["distribution_cfg"].update(init_std=1.)
        settings_dict["critic"].update(hidden_dims=[512, 256, 128])
        settings_dict["algorithm"].update(class_name="wtw_fixed:WtwPPO", learning_rate=1e-3, schedule="adaptive",
                                          num_learning_epochs=5)
    elif warmstart:
        settings_dict["actor"].update(class_name="wtw_actor:WtwActor", checkpoint_dir=str(args.checkpoints))
        if args.lowlevel_observation == 'wtw-paper69':
            settings_dict['actor']['paper_residual'] = True
        elif args.lowlevel_observation == 'wtw73':
            settings_dict['actor']['base_velocity'] = True
        settings_dict["actor"]["distribution_cfg"].update(init_std=.1, std_range=(.05, .2), learn_std=False)
        settings_dict["algorithm"]["entropy_coef"] = 0.
        settings_dict["critic"]["obs_normalization"] = True
    vec_env = env if selector else RslRlVecEnvWrapper(env)
    runner_cls = PeriodicCheckpointRunner if interval else OnPolicyRunner
    runner = runner_cls(vec_env, settings_dict, log_dir=str(log_dir) if log_dir else None, device=args.device)
    if lta_initialized:
        from learning_to_adapt_selector import FixedObservationNormalization, initialize_actor

        actor = runner.alg.actor
        actor.obs_normalizer = FixedObservationNormalization(actor.obs_dim).to(args.device)
        if not args.selector_checkpoint:
            max_error = initialize_actor(actor, args.lta_policy_dir, env.action_names, env.get_observations())
            print(f"SELECTOR_WARMSTART matched_logits_max_error={max_error:.3g} actions={env.action_names}", flush=True)
        runner.alg.optimizer = torch.optim.Adam([
            {"params": actor.parameters(), "lr": 3e-5},
            {"params": runner.alg.critic.parameters(), "lr": settings_dict["algorithm"]["learning_rate"]},
        ])
    if warmstart and not wtw_fixed:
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
                load_cfg = {"actor": True, "critic": env.cfg.training_gait_profiles != WTW_SEVEN_GAITS}
            elif args.training_stage in ("flat-heading", "flat-start", "flat-transition", "flat-stand", "wtw-fixed"):
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                same_stage = (saved.get("infos") or {}).get("training_stage") == args.training_stage
                load_cfg = {"actor": True, "critic": True, "optimizer": same_stage, "iteration": same_stage}
                del saved
            infos = runner.load(str(checkpoint), load_cfg=load_cfg, map_location=args.device)
            if args.mode.endswith("train") and (infos or {}).get("completed_updates") is not None:
                runner.current_learning_iteration = infos["completed_updates"]
            elif (not selector and interval and checkpoint.name == "latest.pt"
                    and load_cfg and load_cfg.get("iteration")):
                # The legacy final save records the zero-based index of the completed update.
                runner.current_learning_iteration += 1
        except RuntimeError as exc:
            if selector and "size mismatch" in str(exc):
                raise ValueError("The selector checkpoint does not match the configured observations or gait actions.") from exc
            raise
    if warmstart and not wtw_fixed and args.actor_learning_rate is not None:
        # Restore optimizer moments first, then apply the explicit new step size.
        runner.alg.optimizer.param_groups[0]["lr"] = args.actor_learning_rate
    return runner


def frozen_wtw(args):
    import torch

    if args.lowlevel_checkpoint:
        state = torch.load(args.lowlevel_checkpoint, map_location=args.device, weights_only=False)
        if args.lowlevel_observation == 'paper69':
            from rsl_rl.models import MLPModel
            from tensordict import TensorDict
            from paper_locomotion import PAPER_LOCOMOTION_DIM, PAPER_LOCOMOTION_ACTIVATION, PAPER_LOCOMOTION_HIDDEN

            example = TensorDict({'policy': torch.zeros(1, PAPER_LOCOMOTION_DIM, device=args.device)}, batch_size=[1])
            model = MLPModel(example, {'actor': ['policy']}, 'actor', 12, PAPER_LOCOMOTION_HIDDEN,
                             PAPER_LOCOMOTION_ACTIVATION, obs_normalization=True).to(args.device)
            model.load_state_dict({key: value for key, value in state['actor_state_dict'].items()
                                   if not key.startswith('distribution.')}, strict=True)
            return model.eval().requires_grad_(False)
        weights = {key.removeprefix("mlp."): value for key, value in state["actor_state_dict"].items()
                   if key.startswith("mlp.")}
        if "adaptation.0.weight" in weights:
            from wtw_actor import WtwNetwork

            model = WtwNetwork(args.checkpoints, paper_residual=args.lowlevel_observation == 'wtw-paper69',
                               base_velocity=args.lowlevel_observation == 'wtw73')
        else:
            from rsl_rl.modules import MLP
            from go2_env import OBS_SIZE, HISTORY

            model = MLP(OBS_SIZE * HISTORY, 12, [512, 256, 128], "elu")
        model = model.to(args.device).eval()
        model.load_state_dict(weights, strict=True)
        model.requires_grad_(False)

        @torch.no_grad()
        def trained_policy(obs):
            return model(obs["policy"])

        return trained_policy

    if args.lowlevel_observation == 'wtw73':
        from wtw_actor import WtwNetwork

        model = WtwNetwork(args.checkpoints, base_velocity=True).to(args.device).eval().requires_grad_(False)
        return lambda obs: model(obs['policy'])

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
    gait_profiles = env.cfg.training_gait_profiles
    profiles = gait_profiles if args.gait_suite else {args.gait: gait_profiles[args.gait]}
    if args.eval_gaits:
        profiles = {name: gait_profiles[name] for name in args.eval_gaits}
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
                valid = (ages > round(1. / env.step_dt)) & ~terminated & ~truncated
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
                if video and step % round(.04 / env.step_dt) == 0:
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
    if args.lowlevel_hz == 500:
        cfg.sim.dt = .001
        cfg.sim.render_interval = 20
        cfg.decimation = 2
        cfg.history_sample_stride = 10
        if args.actuator == "network":
            cfg.actuator_stride = 5
    elif args.selector_hz == 100:
        cfg.decimation = 2
        cfg.locomotion_stride = 2
    if args.lowlevel_hz == 500 or args.lowlevel_paper_gaits:
        cfg.training_gait_profiles = PAPER_FREQUENCY_GAITS
    if args.train_gaits == "trot-run":
        cfg.training_gait_profiles = {gait: cfg.training_gait_profiles[gait] for gait in ("trotting", "running")}
    if args.train_gaits == "wtw-seven":
        cfg.training_gait_profiles = WTW_SEVEN_GAITS
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.scene.num_envs = args.num_envs
    cfg.actuator = args.actuator
    cfg.lag = args.lag
    cfg.training = args.mode == "train"
    cfg.train_gaits = args.train_gaits
    cfg.lowlevel_vx_max = args.lowlevel_vx_max
    cfg.lowlevel_vx_min = args.lowlevel_vx_min
    cfg.wtw_paper_config = args.wtw_paper_config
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
    cfg.train_speed_transition_fraction = args.train_speed_transition_fraction
    cfg.train_speed_transition_profile = args.train_speed_transition_profile
    cfg.train_dwell=tuple(args.train_dwell)
    source_checkpoint = args.lowlevel_checkpoint if args.mode.startswith("adapt-") else args.checkpoint
    if source_checkpoint:
        saved = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
        if (saved.get("infos") or {}).get("training_stage") == "wtw-fixed" and args.mode == "play":
            cfg.training_gait_profiles = WTW_SEVEN_GAITS
        saved_observation = (saved.get('infos') or {}).get('lowlevel_observation', 'wtw')
        if args.lowlevel_observation is not None and args.lowlevel_observation != saved_observation:
            raise ValueError(f'Locomotion checkpoint uses {saved_observation} observations.')
        args.lowlevel_observation = saved_observation
        saved_hz = (saved.get("infos") or {}).get("lowlevel_hz", 50)
        if saved_hz != args.lowlevel_hz:
            raise ValueError(f"Locomotion checkpoint runs at {saved_hz} Hz. Use --lowlevel-hz {saved_hz}.")
        saved_actuator = (saved.get("infos") or {}).get("actuator")
        if saved_actuator and saved_actuator != cfg.actuator:
            raise ValueError(f"Locomotion checkpoint uses the {saved_actuator} actuator. Use --actuator {saved_actuator}.")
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
    cfg.lowlevel_observation = args.lowlevel_observation or 'wtw'
    if cfg.lowlevel_observation == 'paper69':
        from paper_locomotion import PAPER_LOCOMOTION_DIM

        if args.lowlevel_init == 'pretrained' or (not cfg.training and not source_checkpoint):
            raise ValueError('paper69 requires training from random initialization or a matching checkpoint.')
        cfg.observation_space = PAPER_LOCOMOTION_DIM
    elif cfg.lowlevel_observation == 'wtw73':
        from wtw_actor import WTW_HISTORY, WTW_VELOCITY_SIZE

        cfg.observation_space += WTW_HISTORY * WTW_VELOCITY_SIZE
    elif cfg.lowlevel_observation == 'wtw-paper69':
        from paper_locomotion import PAPER_LOCOMOTION_DIM

        cfg.observation_space += PAPER_LOCOMOTION_DIM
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
    released_selector = args.selector_baseline == "learning-to-adapt"
    paper_observation = released_selector or args.selector_profile == "paper66"
    gait_profiles = PAPER_FREQUENCY_GAITS if args.selector_profile == "paper66" else cfg.training_gait_profiles
    if released_selector or (args.selector_gaits == "wtw-four" and args.selector_profile == "paper66"):
        from learning_to_adapt_selector import GAIT_PROFILES, LearningToAdaptSelector

        gait_profiles = GAIT_PROFILES
    if args.selector_gaits == "trot-run":
        gait_profiles = {name: gait_profiles[name] for name in ("trotting", "running")}
    elif args.selector_gaits == "wtw-seven":
        gait_profiles = WTW_SEVEN_GAITS
    elif args.selector_gaits == "wtw-four":
        gait_profiles = {name: gait_profiles[name] for name in WTW_FOUR_GAITS}
    use_profiles = (adaptive or args.gait not in GAITS or cfg.training_gait_profiles == WTW_SEVEN_GAITS
                    or (cfg.training and args.train_gaits != "original")
                    or ((args.lowlevel_hz == 500 or args.lowlevel_paper_gaits) and args.gait in gait_profiles))
    profile = gait_profiles[args.gait] if use_profiles else (args.frequency, *GAITS[args.gait], args.duty)
    commands = [args.vx, args.vy, args.yaw_rate, 0., *profile, .08, 0., 0., .25, .40, 0.]
    motor = torch.jit.load(str(args.motor_file), map_location=args.device).eval() if args.actuator == "network" else None
    if args.adapt_terrain == "rough":
        from gait_adaptation import configure_adapt_terrain
        configure_adapt_terrain(cfg, args.seed)
    if args.domain_randomization != "off":
        from domain_randomization import configure_domain, domain_settings

        configure_domain(cfg, args.domain_randomization)
    if adaptive:
        from gait_adaptation import AdaptationEnv
        env = AdaptationEnv(cfg, commands, motor, randomize_commands=args.mode == "adapt-train",
                            render_mode="rgb_array" if args.video_dir else None, gait_profiles=gait_profiles,
                            forward_tracking_weight=args.selector_forward_weight,
                            high_speed_curriculum=args.selector_high_speed_curriculum,
                            zero_to_two=args.selector_zero_to_two,
                            stand_mismatch_weight=args.selector_stand_mismatch_weight,
                            v8_curriculum=args.selector_v8_curriculum,
                            pause_transition_reward=args.selector_pause_transition_reward,
                            paper_contact_weight=args.selector_paper_contact_weight,
                            paper_low_speed_tracking_weight=args.selector_paper_low_speed_tracking_weight)
    else:
        env = Go2Env(cfg, commands, motor, render_mode="rgb_array" if args.video_dir else None)
    try:
        if not adaptive:
            print(f"CONTROL_CLOCK locomotion_hz={1. / env.step_dt:g} physics_hz={1. / cfg.sim.dt:g} "
                  f"actuator_hz={1. / (cfg.actuator_stride * cfg.sim.dt):g}", flush=True)
        domain = domain_settings(env) if args.domain_randomization != "off" else None
        if args.terrain_column is not None:
            env.terrain.env_origins[:] = env.terrain.terrain_origins[args.terrain_level, args.terrain_column]
            env.terrain.terrain_levels.fill_(args.terrain_level)
            env.terrain.terrain_types.fill_(args.terrain_column)
        elif args.terrain_profile == "challenging" and args.mode == "adapt-play" and args.adapt_terrain == "rough":
            env.terrain.env_origins[:] = env.terrain.terrain_origins[args.terrain_level, env.terrain.terrain_types]
            env.terrain.terrain_levels.fill_(args.terrain_level)
        if adaptive:
            from gait_adaptation import GaitSelectorEnv, play_selector
            selector = GaitSelectorEnv(env, frozen_wtw(args), tuple(gait_profiles).index(args.gait),
                                       args.gait_hold_steps, paper_observation=paper_observation,
                                       mask_transitions=args.selector_gaits == "trot-run" or env.v8_curriculum,
                                       dwell_cycles=args.selector_gait_dwell_cycles,
                                       rule_pd_stand=args.selector_rule_pd_stand,
                                       cooldown_seconds=args.selector_cooldown_seconds)
            decision_hz = 1. / (env.step_dt * selector.hold_steps)
            locomotion_hz = 1. / (env.step_dt * cfg.locomotion_stride)
            print(f"CONTROL_CLOCK selector_hz={decision_hz:g} locomotion_hz={locomotion_hz:g} "
                  f"physics_hz={1. / cfg.sim.dt:g}", flush=True)
            selector.pair_dwell_times = args.pair_dwell_times
            selector.log_fast_gaits = args.selector_diagnostics and args.mode == "adapt-train"
            if args.mode == "adapt-train":
                output = args.output or Path("runs/isaaclab/go2_adapt") / datetime.now().strftime("%Y%m%d-%H%M%S")
                output.mkdir(parents=True, exist_ok=True)
                runner = runner_for(selector, args, output, selector=True)
                runner.save(str(output / "initial.pt"))
                import json
                import v8_selector
                from gait_adaptation import V9_COMMAND_SAMPLING, V9_FLAT_REWARD
                (output / "training_config.json").write_text(json.dumps({
                    **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
                    "effective_yaw_feedback_gain": cfg.yaw_feedback_gain,
                    "effective_yaw_feedback_filter": cfg.yaw_feedback_filter,
                    "effective_heading_feedback_gain": cfg.heading_feedback_gain,
                    "effective_spawn_height": cfg.robot.init_state.pos[2],
                    "effective_pronk_heading_gain_scale": cfg.pronk_heading_gain_scale,
                    "effective_yaw_feedback_limit": cfg.yaw_feedback_limit,
                    "selector_obs_dim": selector.get_observations()["policy"].shape[-1],
                    "selector_action_order": selector.action_names,
                    "effective_selector_hz": decision_hz,
                    "effective_selector_cooldown_s": args.selector_cooldown_seconds,
                    "effective_selector_cooldown_control_steps": selector.cooldown_steps,
                    "effective_locomotion_hz": locomotion_hz,
                    "rollout_steps": runner.cfg["num_steps_per_env"],
                    "rollout_seconds": runner.cfg["num_steps_per_env"] / decision_hz,
                    "ppo_gamma": runner.cfg["algorithm"]["gamma"],
                    "ppo_lam": runner.cfg["algorithm"]["lam"],
                    "ppo_num_mini_batches": runner.cfg["algorithm"]["num_mini_batches"],
                    "ppo_learning_rate": 5e-4 if args.terrain_profile == "paper-fractal" else 3e-4,
                    **({"ppo_actor_learning_rate": 3e-5} if args.selector_init == "learning-to-adapt" else {}),
                    "effective_gait_profiles": gait_profiles,
                    **({"forward_command_bins_m_s": env.vx_bins.tolist()} if env.vx_bins is not None else {}),
                    **({cfg.selector_reward.replace("-", "_"): env.paper_reward_settings} if env.uses_axis_tracking else {}),
                    **({"fixed_power": env.fixed_power_settings} if env.fixed_power_settings is not None else {}),
                    **({"v9_flat_reward": V9_FLAT_REWARD} if args.selector_reward == "v9-flat" else {}),
                    **({"v9_command_sampling": V9_COMMAND_SAMPLING} if args.selector_reward == "v9-flat" else {}),
                    **({"v8_reward": env.v8_reward_settings} if env.v8_reward_settings is not None else {}),
                    **({"paper_low_speed_window_m_s": v8_selector.PAPER_CONTACT_SPEED_WINDOW_M_S}
                       if env.paper_contact_weight or env.paper_low_speed_tracking_weight else {}),
                    **({"paper_low_speed_forward_error_scale_m_s": v8_selector.PAPER_LOW_SPEED_FORWARD_ERROR_SCALE_M_S}
                       if env.paper_low_speed_tracking_weight else {}),
                    **({"v8_curriculum": v8_selector.CURRICULUM,
                        "paper_reward_step_scale": env.step_dt if env.uses_paper_reward else None}
                       if env.v8_curriculum and args.selector_reward != "v9-flat" else {}),
                    **({"paper_reward_step_scale": env.step_dt} if env.v8_curriculum
                       and args.selector_reward == "v9-flat" else {}),
                    **({"v8_stand_low_target_stop_probability": v8_selector.STAND_LOW_TARGET_STOP_PROBABILITY}
                       if env.v8_curriculum and cfg.enable_stand else {}),
                    **({"scene_command_sampling": {"vx_m_s": env.vx_bins.tolist()
                        if env.vx_bins is not None else [0., 1.5], "vy_m_s": 0.,
                        "yaw_rate_rad_s": [-1., 1.], "ramp_s": [0., .5], "hold_s": 4.,
                        "zero_command_fraction": .2 if cfg.enable_stand else 0.}} if env.paper_commands else {}),
                }, indent=2) + "\n")
                runner.learn(num_learning_iterations=args.iterations)
                runner.save(str(output / "latest.pt"))
                print(f"gait selector checkpoint: {output / 'latest.pt'}", flush=True)
            else:
                if args.selector_baseline == "trained":
                    policy = runner_for(selector, args, selector=True).get_inference_policy(device=args.device)
                elif args.selector_baseline == "learning-to-adapt":
                    policy = LearningToAdaptSelector(selector, args.lta_policy_dir, args.lta_selection)
                elif args.selector_baseline == "trot":
                    policy = lambda obs: torch.zeros(env.num_envs, 1, device=args.device)
                elif args.selector_baseline == "run":
                    policy = lambda obs: torch.ones(env.num_envs, 1, device=args.device)
                elif args.selector_baseline == "stop-start":
                    def policy(obs):
                        stopped = (env.commands[:, :2].norm(dim=-1) < .05) & (env.commands[:, 2].abs() < .08)
                        return (stopped.long() * selector.action_names.index("stand"))[:, None]
                elif args.selector_baseline in ADAPT_GAITS:
                    index = selector.action_names.index(args.selector_baseline)
                    policy = lambda obs: torch.full((env.num_envs, 1), index, device=args.device)
                elif args.selector_baseline == "cycle":
                    cycle_count = len(WTW_FOUR_GAITS if args.selector_gaits == "wtw-four" else ADAPT_GAITS)
                    policy = lambda obs: torch.full((env.num_envs, 1),
                        (selector.low_step_count // 100) % cycle_count, device=args.device)
                elif args.selector_baseline == "pairs":
                    indices = torch.arange(env.num_envs, device=args.device)
                    pair_gaits = tuple(WTW_FOUR_GAITS if args.selector_gaits == "wtw-four" else ADAPT_GAITS)
                    alternatives = len(pair_gaits) - 1
                    sources = (indices // alternatives) % len(pair_gaits)
                    targets = indices % alternatives
                    targets = targets + (targets >= sources).long()
                    if args.pair_source:
                        sources.fill_(pair_gaits.index(args.pair_source))
                        targets.fill_(pair_gaits.index(args.pair_target))
                    pairs_per_group = len(pair_gaits) * alternatives
                    dwell = env.commands.new_tensor(args.pair_dwell_times)[
                        (indices // pairs_per_group) % len(args.pair_dwell_times)]
                    dwell_steps = (dwell/env.step_dt).round().long()
                    def pair_index():
                        index = selector.low_step_count // dwell_steps
                        return index.clamp(max=args.pair_max_switches) if args.pair_max_switches else index
                    policy = lambda obs: torch.where(pair_index() % 2 == 0,
                                                     sources, targets)[:, None]
                else:
                    policy = lambda obs: torch.randint(len(selector.action_names), (env.num_envs, 1), device=args.device)
                if args.selector_diagnostics:
                    from diagnose_fast_gait_selection import diagnose

                    output = args.output or Path("runs/isaaclab/go2_fast_gait_diagnostics.json")
                    diagnose(selector, policy, args.vx_schedule, args.speed_segment_seconds, output)
                else:
                    output = args.output or Path("runs/isaaclab/go2_adapt_replay.csv")
                    play_selector(selector, policy, args.steps, output, video_dir=args.video_dir,
                                  vx_schedule=args.vx_schedule, speed_segment_seconds=args.speed_segment_seconds,
                                  lateral_impulse=args.lateral_impulse)
        elif cfg.training:
            output = args.output or Path("runs/isaaclab/go2_train") / datetime.now().strftime("%Y%m%d-%H%M%S")
            output.mkdir(parents=True, exist_ok=True)
            runner = runner_for(env, args, output)
            checkpoint_infos={"training_stage": args.training_stage,
                                                         "train_gaits": cfg.train_gaits,
                                                         "startup_mode": cfg.startup_mode,
                                                         "yaw_feedback_gain": cfg.yaw_feedback_gain,
                                                         "yaw_feedback_filter": cfg.yaw_feedback_filter,
                                                         "heading_feedback_gain": cfg.heading_feedback_gain,
                                                         "yaw_feedback_limit": cfg.yaw_feedback_limit,
                                                         "pronk_heading_gain_scale": cfg.pronk_heading_gain_scale,
                                                         "spawn_height": cfg.robot.init_state.pos[2],
                                                         "transition_method":cfg.transition_method,
                                                         "learned_stand":cfg.learned_stand,
                                                         "train_switches":cfg.train_switches,
                                                         "train_speed_transition_fraction":cfg.train_speed_transition_fraction,
                                                         "train_speed_transition_profile":cfg.train_speed_transition_profile,
                                                         "lowlevel_hz":args.lowlevel_hz,
                                                         "lowlevel_observation":cfg.lowlevel_observation,
                                                         "actuator":cfg.actuator}
            if args.lowlevel_save_interval:
                runner.checkpoint_infos = checkpoint_infos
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
                "effective_lowlevel_hz": 1. / env.step_dt,
                "effective_physics_hz": 1. / cfg.sim.dt,
                "effective_actuator_hz": 1. / (cfg.actuator_stride * cfg.sim.dt),
                "effective_actuator_lag_s": cfg.lag * cfg.sim.dt,
                "effective_gait_profiles": cfg.training_gait_profiles,
                "rollout_steps": runner.cfg["num_steps_per_env"],
                "ppo_gamma": runner.cfg["algorithm"]["gamma"],
                "ppo_lam": runner.cfg["algorithm"]["lam"],
                **({"fixed_gait_vx_limits_m_s": [-cfg.lowlevel_vx_max, cfg.lowlevel_vx_max]}
                   if cfg.training_stage == "wtw-fixed" else {}),
                **({"wtw_paper_curriculum": {"yaw_rate_limits_rad_s": [-5., 5.], "velocity_bin_width": .5,
                                             "thresholds": [.8, .7, .95, .95]}}
                   if cfg.wtw_paper_config else {}),
                **({"domain_settings": domain} if domain is not None else {}),
            }, indent=2, default=str) + "\n")
            runner.learn(num_learning_iterations=args.iterations,
                         init_at_random_ep_len=args.training_stage not in ('flat-transition', 'flat-stand'))
            runner.save(str(output / "latest.pt"), infos=checkpoint_infos)
            if env.transition_curriculum is not None:
                (output/'transition_sampling.json').write_text(json.dumps(env.transition_curriculum.statistics(),indent=2)+'\n')
            if env.wtw_fixed_training is not None:
                (output / "wtw_curriculum.json").write_text(json.dumps(env.wtw_fixed_training.statistics(), indent=2) + "\n")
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
