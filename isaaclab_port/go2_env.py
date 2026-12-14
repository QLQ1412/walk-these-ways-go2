"""Isaac Lab physics and tensor interface for the released Go2 policy."""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.terrains.trimesh.utils import make_plane
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from gait_profiles import ADAPT_GAITS
from wtw_actor import WTW_FRAME_SIZE, WTW_HISTORY, WTW_VELOCITY_SIZE

LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{leg}_{joint}_joint" for leg in LEGS for joint in ("hip", "thigh", "calf"))
STAND = (.1, .8, -1.5, -.1, .8, -1.5, .1, 1., -1.5, -.1, 1., -1.5)
GAITS = {"pronking": (0., 0., 0.), "trotting": (.5, 0., 0.),
         "bounding": (0., .5, 0.), "pacing": (0., 0., .5)}
OBS_SIZE, HISTORY = WTW_FRAME_SIZE, WTW_HISTORY


class LocalPlane(TerrainImporter):
    def import_ground_plane(self, name, size=(1000., 1000.)):
        self.import_mesh(name, make_plane(size, height=0.))


@configclass
class Go2Cfg(DirectRLEnvCfg):
    sim = sim_utils.SimulationCfg(dt=.005, render_interval=4, physics=PhysxCfg())
    decimation = 4
    locomotion_stride: int = 1
    history_sample_stride: int = 1
    actuator_stride: int = 1
    episode_length_s = 20.
    action_space = 12
    observation_space = OBS_SIZE * HISTORY
    state_space = 0
    scene = InteractiveSceneCfg(num_envs=1, env_spacing=4., replicate_physics=True)
    terrain = TerrainImporterCfg(
        class_type=LocalPlane, prim_path="/World/Ground", terrain_type="plane",
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.4, .4, .4)),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=1.),
    )
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0., 0., .42), joint_pos=dict(zip(JOINTS, STAND)), joint_vel={".*": 0.},
        ),
        actuators={"legs": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=0., damping=0.)},
    )
    actuator: str = "network"
    lag: int = 6
    training: bool = False
    domain_randomization: str = "off"
    lowlevel_observation: str = "wtw"
    train_gaits: str = "original"
    lowlevel_vx_max: float = 1.2
    lowlevel_vx_min: float = .5
    wtw_paper_config: bool = False
    training_gait_profiles: dict = ADAPT_GAITS
    training_stage: str = "legacy"
    ground_contact_only: bool = True
    grid_floor_visual: bool = False
    yaw_feedback_gain: float = 0.
    yaw_feedback_filter: str = "ema"
    heading_feedback_gain: float = 0.
    yaw_feedback_limit: float = 1.
    pronk_heading_gain_scale: float = 1.
    startup_mode: str = "legacy"
    selector_transition_s: float = .1
    transition_method: str = "fixed"
    transition_leg_length: float = .426
    transition_max_speed: float = 2.5
    transition_trace: bool = False
    enable_stand: bool = False
    learned_stand: bool = False
    start_standing: bool = False
    transition_warmup_s: float = 0.
    selector_reward: str = "legacy"
    terrain_profile: str = "standard"
    startup_penalty_scale: float = 1.
    train_switches: bool = False
    train_stable_fraction: float = .25
    train_speed_transition_fraction: float = 0.
    train_speed_transition_profile: str = 'balanced'
    train_dwell: tuple = (2.,4.)


def use_urdf(cfg, path, directory, collision_only=False):
    path = path.resolve()
    robot = ET.parse(path)
    if collision_only:
        for link in robot.findall("link"):
            for visual in link.findall("visual"):
                link.remove(visual)
    for mesh in robot.iter("mesh"):
        src = (path.parent / mesh.attrib["filename"]).resolve()
        if not src.is_file():
            raise FileNotFoundError(src)
        mesh.attrib["filename"] = str(src)
    names = set()
    root = robot.getroot()
    for material in root.findall("material"):
        name = material.attrib["name"]
        if name in names:
            root.remove(material)
        names.add(name)
    prepared = directory / "go2.urdf"
    robot.write(prepared, encoding="utf-8", xml_declaration=True)
    cfg.robot.spawn = sim_utils.UrdfFileCfg(
        asset_path=str(prepared), usd_dir=str(directory / "usd"), fix_base=False,
        merge_fixed_joints=False, activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1.),
    )


class Go2Env(DirectRLEnv):
    def __init__(self, cfg, commands, actuator_model=None, render_mode=None):
        super().__init__(cfg, render_mode=render_mode)
        self.motor = actuator_model
        self.joints, _ = self.robot.find_joints(JOINTS, preserve_order=True)
        self.nominal = self.robot.data.default_joint_pos.torch[:, self.joints]
        self.limits = self.robot.data.joint_effort_limits.torch[:, self.joints].clone()
        self.commands = torch.tensor(commands, device=self.device).expand(self.num_envs, -1).clone()
        self.locomotion_noise = None
        if cfg.domain_randomization == "train":
            from domain_randomization import LocomotionNoise

            self.locomotion_noise = LocomotionNoise(self)
        self.command_scales = self.commands.new_tensor([2., 2., .25, 2., 1., 1., 1., 1., 1., .15, .3, .3, 1., 1., 1.])
        self.phase = self.commands.new_zeros(self.num_envs)
        self.stand_control = None
        self.phase_frequency = None
        self.scheduled_foot_offsets = None
        self.scheduled_phase_enabled = torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        self.observe_base_velocity = cfg.lowlevel_observation == 'wtw73'
        frame_size = OBS_SIZE + (WTW_VELOCITY_SIZE if self.observe_base_velocity else 0)
        self.history = self.commands.new_zeros(self.num_envs, HISTORY, frame_size)
        self.paper_locomotion = None
        if cfg.lowlevel_observation in ('paper69', 'wtw-paper69'):
            from paper_locomotion import PaperLocomotionObservation

            self.paper_locomotion = PaperLocomotionObservation(self, LEGS)
        self.actions = torch.zeros_like(self.nominal)
        self.last_actions = self.actions.clone()
        self.torque = self.actions.clone()
        self.lag = self.actions.new_zeros(self.num_envs, cfg.lag + 1, 12)
        self.motor_state = self.actions.new_zeros(self.num_envs, 12, 4)
        self.target_offset = self.actions.clone()
        self.action_scale = self.actions.new_tensor([.125, .25, .25] * 4)
        self.history_step = -1
        self.just_reset = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self.control_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.command_stride = max(1, round(.02 / self.step_dt))
        self.training_gait_table = self.commands.new_tensor(list(cfg.training_gait_profiles.values()))
        self.wtw_fixed_training = None
        if cfg.training_stage == "wtw-fixed":
            from wtw_fixed import WtwFixedTraining

            self.wtw_fixed_training = WtwFixedTraining(self)
        self.training_profile_start = self.commands[:,4:9].clone()
        self.training_profile_target = self.training_profile_start.clone()
        self.training_transition_elapsed = self.commands.new_full((self.num_envs,), .5)
        self.training_scheduler = None
        if cfg.train_switches and cfg.transition_method != "fixed":
            from gait_transition import GaitTransition
            self.training_scheduler = GaitTransition(self.commands[:, 4:9], self.step_dt,
                cfg.transition_method, cfg.transition_leg_length, cfg.transition_max_speed,
                cfg.robot.init_state.pos[2])
            self.phase_frequency = self.training_scheduler.clock_frequency
            self.scheduled_foot_offsets = self.training_scheduler.foot_offsets
        self.filtered_yaw_rate = self.commands.new_zeros(self.num_envs)
        self.locomotion_dt = self.step_dt * cfg.locomotion_stride
        self.yaw_ema_alpha = 1. - .9**(self.locomotion_dt / .02)
        self.yaw_rate_window = self.commands.new_zeros(self.num_envs, max(32, round(.64 / self.locomotion_dt)))
        self.heading_target = self.commands.new_zeros(self.num_envs)
        self.transition_curriculum = None
        if cfg.training and cfg.training_stage == "flat-stand":
            from stand_control import StandControl
            from transition_curriculum import StandCurriculum

            self.stand_control = StandControl(self.commands)
            self.transition_curriculum = StandCurriculum(self.commands, self.step_dt,
                cfg.train_stable_fraction, cfg.train_dwell, self.stand_control, cfg.lowlevel_vx_max,
                cfg.lowlevel_vx_min, cfg.train_speed_transition_fraction, cfg.train_speed_transition_profile)
        elif cfg.training and cfg.training_stage == "flat-transition" and cfg.train_gaits == "trot-run":
            from transition_curriculum import TrotRunCurriculum

            self.transition_curriculum = TrotRunCurriculum(
                self.commands, self.step_dt, cfg.train_dwell, cfg.lowlevel_vx_min, cfg.lowlevel_vx_max)
        elif cfg.training and cfg.training_stage == "flat-transition":
            from transition_curriculum import TransitionCurriculum
            self.transition_curriculum = TransitionCurriculum(self.commands, self.step_dt,
                cfg.train_stable_fraction, cfg.train_dwell, cfg.lowlevel_vx_max,
                cfg.lowlevel_vx_min, cfg.train_speed_transition_fraction, cfg.train_speed_transition_profile)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self.robot
        stage = sim_utils.get_current_stage()
        namespace = "/World/envs/env_0"
        root = stage.GetPrimAtPath(namespace + "/Robot")
        # Mesh children can inherit schemas and repeat a link's name. Prefer a
        # dedicated Physics hierarchy when present, otherwise the shallower link.
        # Some converters legitimately place physical links under Geometry.
        candidates = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        bodies = {}
        for prim in sorted(candidates, key=lambda p: (
            "/Physics/" not in str(p.GetPath()), str(p.GetPath()).count("/"), str(p.GetPath())
        )):
            bodies.setdefault(prim.GetName(), prim)
        self.foot_paths = [f"{leg}_foot" if f"{leg}_foot" in bodies else f"{leg}_calf" for leg in LEGS]
        self.contacts = {}
        monitored = ["base", *self.foot_paths]
        if self.cfg.training_stage == "wtw-fixed":
            monitored.extend(name for name in bodies if name.endswith(("_thigh", "_calf")) and name not in monitored)
        for name in monitored:
            body = bodies[name]
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.)
            path = "/World/envs/env_.*" + str(body.GetPath()).removeprefix(namespace)
            filters = [self.cfg.terrain.prim_path + "/terrain/mesh"] if self.cfg.ground_contact_only and name in self.foot_paths else []
            sensor = ContactSensor(ContactSensorCfg(prim_path=path, filter_prim_paths_expr=filters))
            self.contacts[name] = sensor
            self.scene.sensors[name] = sensor
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        if self.cfg.grid_floor_visual:
            # Keep the trained collision mesh and contact filter unchanged. The
            # official grid asset supplies only the recording's visual surface.
            grid = sim_utils.GroundPlaneCfg(color=None, physics_material=None)
            local_grid = Path(__file__).resolve().parents[1] / "resources/isaaclab_grid/default_environment.usd"
            if local_grid.is_file():
                grid.usd_path = str(local_grid)
            grid_root = grid.func("/World/GridVisual", grid)
            disabled = []
            for prim in Usd.PrimRange(grid_root):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                    disabled.append(str(prim.GetPath()))
            if self.cfg.terrain.terrain_type == "plane":
                UsdGeom.Imageable(stage.GetPrimAtPath(self.cfg.terrain.prim_path + "/terrain/mesh")).MakeInvisible()
            else:
                # Project the same world-space grid material onto the actual
                # rough mesh, keeping its shape visible and its collider intact.
                UsdGeom.Imageable(stage.GetPrimAtPath("/World/GridVisual/Environment")).MakeInvisible()
                sim_utils.bind_visual_material(self.cfg.terrain.prim_path + "/terrain/mesh",
                                               "/World/GridVisual/Looks/theGrid")
            print(f"GRID_FLOOR_VISUAL asset={grid.usd_path} disabled_colliders={disabled}", flush=True)
        self.scene.clone_environments(copy_from_source=False)
        # Generated terrain can place several environments on the same tile.
        # Explicit filtering is also required by Isaac Lab 3's manual GPU scene setup.
        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light = sim_utils.DomeLightCfg(intensity=2000.)
        light.func("/World/Light", light)

    def _pre_physics_step(self, action):
        if self.transition_curriculum is not None:
            sample_events = self.common_step_counter % self.command_stride == 0
            changed, gaits = self.transition_curriculum.step(
                self.control_steps, self.training_scheduler.ready, self.commands, sample_events=sample_events)
            if sample_events:
                self.scheduled_phase_enabled[changed] = True
                self.training_scheduler.begin(self.commands[:, 4:9], self.training_gait_table[gaits], changed,
                    self.robot.data.root_lin_vel_b.torch[:, :2].norm(dim=-1), self.commands[:, :2].norm(dim=-1))
            profile,_=self.training_scheduler.advance()
            self.commands[:,4:9]=profile
        elif self.cfg.training and self.cfg.train_switches:
            switch = (self.control_steps > 0) & (self.control_steps % round(2. / self.step_dt) == 0)
            table = self.training_gait_table
            self.training_profile_start[switch] = self.commands[switch,4:9]
            self.training_profile_target[switch] = table[torch.randint(len(table), (int(switch.sum()),), device=self.device)]
            if self.training_scheduler is not None:
                self.scheduled_phase_enabled[switch & self.training_scheduler.ready] = True
                self.training_scheduler.begin(self.commands[:,4:9], self.training_profile_target,
                    switch & self.training_scheduler.ready, self.robot.data.root_lin_vel_b.torch[:,:2].norm(dim=-1),
                    self.commands[:,:2].norm(dim=-1))
                profile, _ = self.training_scheduler.advance()
            else:
                self.training_transition_elapsed[switch] = 0.
                self.training_transition_elapsed.add_(self.step_dt).clamp_(max=.5)
                blend = self.training_transition_elapsed / .5
                blend = blend.square() * (3 - 2 * blend)
                delta = self.training_profile_target - self.training_profile_start
                delta[:,1:4] = (delta[:,1:4] + .5).remainder(1.) - .5
                profile = self.training_profile_start + blend[:,None] * delta
                profile[:,1:4] = profile[:,1:4].remainder(1.)
            self.commands[:,4:9] = profile
        drive = self.commands if self.stand_control is None else self.stand_control.drive
        self.heading_target.copy_((self.heading_target + drive[:, 2] * self.step_dt + math.pi).remainder(2 * math.pi) - math.pi)
        if self.common_step_counter % self.cfg.locomotion_stride == 0:
            self.last_actions.copy_(self.actions)
        gain = self.startup_gain()
        if self.stand_control is not None and not self.cfg.learned_stand:
            gain = gain * (1. - self.stand_control.weight)
        self.actions.copy_(action.clamp(-10., 10.) * gain[:, None])
        self.target_offset.copy_(self.actions * self.action_scale)
        frequency = self.commands[:,4] if self.phase_frequency is None else self.phase_frequency
        phase_gain = gain
        if self.stand_control is not None and self.cfg.learned_stand:
            phase_gain = phase_gain * (1. - self.stand_control.weight)
        self.phase.copy_((self.phase + self.step_dt * frequency * phase_gain).remainder(1.))
        self.control_steps += 1

    def startup_gain(self):
        if self.cfg.startup_mode != "blend":
            return self.commands.new_ones(self.num_envs)
        blend = ((self.control_steps * self.step_dt - .6) / .6).clamp(0., 1.)
        return blend.square() * (3 - 2 * blend)

    def _apply_action(self):
        self.lag = torch.cat((self.lag[:, 1:], self.target_offset[:, None]), dim=1)
        # The released motor network uses joint error/velocity history at 5 ms intervals.
        if (self._sim_step_counter - 1) % self.cfg.actuator_stride == 0:
            self._update_actuator_torque()
        self.robot.set_joint_effort_target_index(target=self.torque, joint_ids=self.joints)

    def _update_actuator_torque(self):
        data = self.robot.data
        pos, vel = data.joint_pos.torch[:, self.joints], data.joint_vel.torch[:, self.joints]
        error = pos - (self.nominal + self.lag[:, 0])
        if self.cfg.actuator == "network":
            features = torch.stack((error, self.motor_state[..., 0], self.motor_state[..., 1],
                                    vel, self.motor_state[..., 2], self.motor_state[..., 3]), dim=-1)
            torque = self.motor(features.reshape(-1, 6)).reshape_as(pos)
            self.motor_state = torch.stack((error, self.motor_state[..., 0], vel, self.motor_state[..., 2]), dim=-1)
        else:
            torque = -20. * error - .5 * vel
        if self.cfg.startup_mode == "blend" or self.stand_control is not None:
            gain = self.startup_gain()[:, None]
            if self.stand_control is not None and not self.cfg.learned_stand:
                gain = gain * (1. - self.stand_control.weight[:, None])
            # Both controllers follow the same delayed joint target while
            # handing over; holding a different stand target fights leg lift.
            stand = -50. * error - 2. * vel
            torque = (1 - gain) * stand + gain * torque
        if self.locomotion_noise is not None:
            torque = torque * self.locomotion_noise.torque_scale
        self.torque.copy_(torque.clamp(-self.limits, self.limits))

    def _foot_phase(self):
        phase, offset, bound = self.commands[:, 5:8].unbind(-1)
        values = self.phase[:, None] + torch.stack((phase + offset + bound, offset, bound, phase), dim=-1)
        if self.scheduled_foot_offsets is not None:
            scheduled = self.phase[:,None] + self.scheduled_foot_offsets
            values = torch.where(self.scheduled_phase_enabled[:,None],scheduled,values)
        if self.stand_control is not None:
            values = torch.where(self.stand_control.weight[:, None] >= 1., 0., values)
        return values.remainder(1.)

    def _get_observations(self):
        if (self.history_step == self.common_step_counter
                or self.common_step_counter % self.cfg.locomotion_stride != 0):
            return self._locomotion_observation()
        self.history_step = self.common_step_counter
        data = self.robot.data
        drive = self.commands if self.stand_control is None else self.stand_control.drive
        if self.paper_locomotion is not None:
            self.paper_locomotion.observe(drive[:, :3])
            if self.cfg.lowlevel_observation == 'paper69':
                self.just_reset.zero_()
                return self._locomotion_observation()
        policy_commands = self.commands
        if self.cfg.yaw_feedback_gain > 0 or self.cfg.heading_feedback_gain > 0:
            # Use IMU yaw-rate feedback without changing the pretrained 70-D
            # observation layout. Filter gait-frequency gyro oscillations, and
            # preserve the requested command separately for reward/telemetry.
            measured_yaw = data.root_ang_vel_b.torch[:, 2]
            if self.cfg.yaw_feedback_filter == "cycle":
                self.yaw_rate_window = torch.cat((self.yaw_rate_window[:, 1:], measured_yaw[:, None]), dim=1)
                width = self.yaw_rate_window.shape[-1]
                length = (1. / (self.locomotion_dt * self.commands[:, 4])).round().clamp(1, width)
                mask = torch.arange(width, device=self.device)[None] >= width - length[:, None]
                self.filtered_yaw_rate.copy_((self.yaw_rate_window * mask).sum(-1) / length)
            else:
                self.filtered_yaw_rate.lerp_(measured_yaw, self.yaw_ema_alpha)
            feedback_gain = self.cfg.yaw_feedback_gain
            limp, hop, pronk = 0., 0., 0.
            if self.cfg.yaw_feedback_filter == "gait":
                # Bound/Pronk's periodic yaw can be amplified by a shared gyro
                # loop. Schedule compensation for the two drifting profiles,
                # with smooth weights for intermediate selector commands.
                phases = self.commands[:, 5:8]
                limp_delta = (phases - phases.new_tensor([.75, .25, .25]) + .5).remainder(1.) - .5
                hop_delta = (phases + .5).remainder(1.) - .5
                limp = torch.exp(-80. * limp_delta.square().sum(-1))
                hop = .5 * torch.exp(-80. * hop_delta.square().sum(-1)) * (self.commands[:, 4] - 3.).clamp(0., 1.)
                pronk = torch.exp(-80. * hop_delta.square().sum(-1)) * (4. - self.commands[:, 4]).clamp(0., 1.)
                pronk = torch.where(pronk > 1e-4, pronk, 0.)
                feedback_gain = feedback_gain * torch.maximum(limp, hop)
            policy_commands = self.commands.clone()
            q = data.root_quat_w.torch
            yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
                              1 - 2 * (q[:, 1].square() + q[:, 2].square()))
            heading_error = (self.heading_target - yaw + math.pi).remainder(2 * math.pi) - math.pi
            heading_gain = self.cfg.heading_feedback_gain * (1 + 2 * limp + hop)
            heading_gain = heading_gain * (1 - pronk * (1 - self.cfg.pronk_heading_gain_scale))
            policy_commands[:, 2] = (drive[:, 2] + feedback_gain *
                                    (drive[:, 2] - self.filtered_yaw_rate) + heading_gain * heading_error
                                    ).clamp(-self.cfg.yaw_feedback_limit, self.cfg.yaw_feedback_limit)
        if self.stand_control is not None:
            policy_commands = policy_commands.clone()
            policy_commands[:, :2] = drive[:, :2]
            if self.cfg.yaw_feedback_gain == self.cfg.heading_feedback_gain == 0.:
                policy_commands[:, 2] = drive[:, 2]
            policy_commands[:, 2] *= 1. - self.stand_control.weight
            if self.cfg.learned_stand:
                # Use the command channel held at zero by the six-gait port.
                # The original 70-D frame and pretrained actor remain compatible.
                policy_commands[:, 14] = self.stand_control.weight
        if self.cfg.startup_mode == "blend":
            policy_commands = policy_commands.clone()
            policy_commands[:, :3] *= self.startup_gain()[:, None]
        phase = self._foot_phase()
        duty = self.commands[:, 8:9]
        warped = torch.where(phase < duty, .5 * phase / duty, .5 + .5 * (phase - duty) / (1 - duty))
        gravity = data.projected_gravity_b.torch
        joint_pos = data.joint_pos.torch[:, self.joints] - self.nominal
        joint_vel = data.joint_vel.torch[:, self.joints]
        if self.locomotion_noise is not None:
            gravity, joint_pos, joint_vel = self.locomotion_noise.observe(gravity, joint_pos, joint_vel)
        observation = torch.cat((
            gravity, policy_commands * self.command_scales, joint_pos, .05 * joint_vel,
            self.actions, self.last_actions, torch.sin(2 * math.pi * warped),
        ), dim=-1)
        if self.observe_base_velocity:
            observation = torch.cat((observation, data.root_lin_vel_b.torch), dim=-1)
        observation.clamp_(-100., 100.)
        # Commit one historical frame per 20 ms while keeping the latest
        # proprioception fresh for each 500 Hz decision.
        stride = self.cfg.history_sample_stride
        shift = stride == 1 or self.common_step_counter % stride == 1
        earlier = self.history[:, 1:] if shift else self.history[:, :-1]
        history = torch.cat((earlier, observation[:, None]), dim=1)
        initial = observation[:, None].expand(-1, HISTORY, -1) if self.cfg.startup_mode == "history" else 0.
        self.history.copy_(torch.where(self.just_reset[:, None, None], initial, history))
        self.just_reset.zero_()
        return self._locomotion_observation()

    def _locomotion_observation(self, snapshot=True):
        if self.cfg.lowlevel_observation == 'paper69':
            cache = self.paper_locomotion.cache
            return {"policy": cache.clone() if snapshot else cache}
        history = self.history.flatten(1)
        if self.cfg.lowlevel_observation == 'wtw-paper69':
            return {"policy": torch.cat((history, self.paper_locomotion.cache), dim=-1)}
        observations = {"policy": history.clone() if snapshot else history}
        if self.wtw_fixed_training is not None:
            observations["privileged"] = self.wtw_fixed_training.privileged
        return observations

    def _get_dones(self):
        data = self.robot.data
        contact = self.contacts["base"].data.net_forces_w.torch[:, 0].norm(dim=-1)
        height = data.root_pos_w.torch[:, 2]
        if not self.cfg.training:
            # Read before DirectRLEnv resets terminated robots.
            linear = data.root_lin_vel_b.torch
            yaw = data.root_ang_vel_b.torch[:, 2]
            self.replay_state = torch.stack((linear[:, 0], linear[:, 1], yaw, height, contact), dim=-1)
            self.replay_contacts = self.foot_forces()[..., 2].abs() > 1.
            self.replay_stance = self._foot_phase() < self.commands[:, 8:9]
            self.replay_upright = -data.projected_gravity_b.torch[:, 2].clone()
            self.replay_position = data.root_pos_w.torch.clone()
            q = data.root_quat_w.torch
            self.replay_yaw = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
                                         1 - 2 * (q[:, 1].square() + q[:, 2].square()))
            self.replay_heading_error = (self.replay_yaw - self.heading_target + math.pi).remainder(2 * math.pi) - math.pi
            if self.cfg.transition_trace:
                self.replay_rollpitch = torch.stack((
                    torch.atan2(2*(q[:,3]*q[:,0]+q[:,1]*q[:,2]), 1-2*(q[:,0].square()+q[:,1].square())),
                    torch.asin((2*(q[:,3]*q[:,1]-q[:,2]*q[:,0])).clamp(-1.,1.))), dim=-1)
                self.replay_phase = self._foot_phase().clone()
                self.replay_torque = self.torque.abs().amax(-1).clone()
                self.replay_saturation = (self.torque/self.limits).abs().amax(-1).clone()
                joint_vel = data.joint_vel.torch[:, self.joints]
                self.replay_positive_power = (self.torque * joint_vel).clamp_min(0.).sum(-1)
        local = data.root_pos_w.torch - self.terrain.env_origins
        fell = (contact > 1.) | (local[:, 2] < .05)
        if self.cfg.training_stage.startswith("flat-"):
            upright = -data.projected_gravity_b.torch[:, 2]
            fell |= upright < .5
        timeout = self.episode_length_buf >= self.max_episode_length
        if self.cfg.terrain.terrain_type == "generator":
            terrain_size = self.cfg.terrain.terrain_generator.size
            terrain_limit = min(terrain_size) / 2. - .5
            timeout |= (local[:, :2].abs() > terrain_limit).any(-1)
        return fell, timeout

    def _get_rewards(self):
        data = self.robot.data
        linear = data.root_lin_vel_b.torch
        angular = data.root_ang_vel_b.torch
        if self.wtw_fixed_training is not None:
            return self.wtw_fixed_training.reward(linear, angular)
        if self.cfg.training_stage.startswith("flat-"):
            return self._stage1_rewards(linear, angular)
        feet_forces = self.foot_forces()
        stance = (self._foot_phase() < self.commands[:, 8:9]).float()
        track = torch.exp(-(linear[:, :2] - self.commands[:, :2]).square().sum(-1) / .25)
        yaw = torch.exp(-(angular[:, 2] - self.commands[:, 2]).square() / .25)
        gait = 1 - (stance - (feet_forces[..., 2].abs() > 1.).float()).abs().mean(-1)
        power = self.torque.square().sum(-1) * 1e-4
        smooth = .01 * (self.actions - self.last_actions).square().sum(-1)
        tilt = data.projected_gravity_b.torch[:, :2].square().sum(-1)
        return track + .5 * yaw + .5 * gait - power - smooth - .5 * tilt - self.reset_terminated.float()

    def _stage1_rewards(self, linear, angular):
        gravity = self.robot.data.projected_gravity_b.torch
        upright = (-gravity[:, 2]).clamp(0., 1.)
        healthy = (upright > .7).float()
        drive = self.commands if self.stand_control is None else self.stand_control.drive
        track = torch.exp(-(linear[:, :2] - drive[:, :2]).square().sum(-1) / .25)
        yaw = torch.exp(-(angular[:, 2] - drive[:, 2]).square() / .25)
        actual = self.foot_forces()[..., 2].abs() > 1.
        expected = self._foot_phase() < self.commands[:, 8:9]
        gait = (actual == expected).float().mean(-1)
        local_z = self.robot.data.root_pos_w.torch[:, 2] - self.terrain.env_origins[:, 2]
        # Includes the z component: an inverted robot cannot avoid the tilt cost.
        orientation = gravity[:, :2].square().sum(-1) + (gravity[:, 2] + 1.).square()
        reward = healthy * (3. * track + .5 * yaw + gait)
        if self.cfg.training_stage == "flat-heading":
            # A forward-speed-only gate missed the visible Limp heading drift.
            # Correct yaw while retaining the original gait/contact objectives.
            yaw_error = angular[:, 2] - self.commands[:, 2]
            reward += healthy * (1.5 * yaw - yaw_error.square())
        if self.cfg.training_stage in ("flat-start","flat-transition","flat-stand"):
            # Frequent short episodes expose actual cold starts to PPO. This
            # penalty includes the whole start, rather than discarding it.
            window = 2.5 if self.cfg.startup_mode == "blend" else 1.2
            early = (self.control_steps * self.step_dt < window).float()
            phases = self.commands[:, 5:8]
            limp = torch.exp(-80 * (phases - phases.new_tensor([.75,.25,.25])).square().sum(-1))
            pronk = torch.exp(-80 * phases.square().sum(-1))
            bound = torch.exp(-80 * (phases - phases.new_tensor([0.,.5,0.])).square().sum(-1))
            floor = .28 - .06 * limp - .04 * pronk - .02 * bound
            reward -= self.cfg.startup_penalty_scale * early * (400 * (floor - local_z).clamp_min(0.).square()
                               + 8 * linear[:, 2].clamp_max(0.).square())
        reward -= 2. * orientation + 15. * (local_z - .30).square()
        reward -= linear[:, 2].square() + .1 * angular[:, :2].square().sum(-1)
        reward -= .00005 * self.torque.square().sum(-1)
        reward -= .005 * (self.actions - self.last_actions).square().sum(-1)
        if self.cfg.learned_stand and self.stand_control is not None:
            stillness = torch.exp(-40. * linear[:, :2].square().sum(-1) - 8. * angular[:,2].square())
            joint_error = (self.robot.data.joint_pos.torch[:, self.joints] - self.nominal).square().mean(-1)
            reward += self.stand_control.weight * (2. * stillness + actual.float().mean(-1) - joint_error)
        self.extras["log"] = {
            "Stage1/tracking": track.mean(), "Stage1/upright": upright.mean(),
            "Stage1/contact_match": gait.mean(), "Stage1/fall_rate": self.reset_terminated.float().mean(),
            "Stage1/vx": linear[:, 0].mean(), "Stage1/vx_command": drive[:, 0].mean(),
            "Stage1/action_abs_max": self.actions.abs().amax(),
        }
        if self.transition_curriculum is not None:
            pairs = self.transition_curriculum.pair_counts
            possible = pairs.numel() - len(pairs)
            self.extras["log"].update({
                "Transitions/pair_coverage": (pairs > 0).float().sum() / possible,
                "Transitions/total_switches": pairs.sum().float(),
                "Transitions/active_fraction":(~self.training_scheduler.ready).float().mean(),
                "Transitions/steady_episode_fraction":self.transition_curriculum.stable.float().mean(),
            })
        if self.cfg.learned_stand and self.stand_control is not None:
            standing = self.stand_control.weight >= 1.
            count = standing.float().sum().clamp_min(1.)
            self.extras["log"].update({
                "Stand/fraction": standing.float().mean(),
                "Stand/planar_speed": (standing * linear[:, :2].norm(dim=-1)).sum() / count,
                "Stand/four_foot_contact": (standing & actual.all(dim=-1)).float().sum() / count,
            })
        return self.step_dt * reward - 5. * self.reset_terminated.float()

    def foot_forces(self):
        values = []
        for name in self.foot_paths:
            data = self.contacts[name].data
            filtered = data.force_matrix_w
            values.append(filtered.torch[:, 0].sum(dim=1) if filtered is not None else data.net_forces_w.torch[:, 0])
        return torch.stack(values, dim=1)

    def _reset_idx(self, ids):
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(ids)
        data = self.robot.data
        pose = data.default_root_pose.torch[ids].clone()
        pose[:, :3] += self.terrain.env_origins[ids]
        self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)
        position = data.default_joint_pos.torch[ids]
        velocity = data.default_joint_vel.torch[ids]
        if self.locomotion_noise is not None:
            position, velocity = self.locomotion_noise.reset(ids, position, velocity)
        self.robot.write_joint_position_to_sim_index(position=position, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=velocity, env_ids=ids)
        for buffer in (self.phase, self.history, self.actions, self.last_actions, self.torque, self.lag, self.motor_state):
            buffer[ids] = 0.
        self.just_reset[ids] = True
        self.control_steps[ids] = 0
        self.scheduled_phase_enabled[ids] = False
        # A manual reset need not advance common_step_counter. Invalidate the
        # history cache so reset() consumes just_reset exactly once, matching
        # the first rollout instead of returning an extra zero-history frame.
        self.history_step = -1
        self.filtered_yaw_rate[ids] = 0.
        self.yaw_rate_window[ids] = 0.
        q = pose[:, 3:7]
        self.heading_target[ids] = torch.atan2(2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
                                              1 - 2 * (q[:, 1].square() + q[:, 2].square()))
        if self.wtw_fixed_training is not None:
            self.wtw_fixed_training.reset(ids)
        elif self.cfg.training:
            values = torch.rand(len(ids), 4, device=self.device)
            self.commands[ids, :3] = (2 * values[:, :3] - 1) * self.commands.new_tensor([1.5, .6, 1.])
            if self.cfg.training_stage.startswith("flat-"):
                from transition_curriculum import flat_velocity_commands

                self.commands[ids, :3] = flat_velocity_commands(
                    values[:, :3], self.cfg.lowlevel_vx_max, self.cfg.lowlevel_vx_min)
            if self.cfg.train_gaits in ("six", "trot-run"):
                profiles = self.training_gait_table
                self.commands[ids, 4:9] = profiles[torch.randint(len(profiles), (len(ids),), device=self.device)]
            else:
                gait = self.commands.new_tensor(list(GAITS.values()))
                self.commands[ids, 5:8] = gait[torch.randint(len(GAITS), (len(ids),), device=self.device)]
                self.commands[ids, 4] = 2. + 2. * values[:, 3]
            if self.transition_curriculum is not None:
                commands = self.commands[ids]
                self.transition_curriculum.reset(ids, commands)
                self.commands[ids, :3] = commands[:, :3]
                self.commands[ids, 4:9] = self.training_gait_table[self.transition_curriculum.gait[ids]]
        self.training_profile_start[ids] = self.commands[ids,4:9]
        self.training_profile_target[ids] = self.commands[ids,4:9]
        self.training_transition_elapsed[ids] = .5
        if self.training_scheduler is not None:
            self.training_scheduler.reset(ids, self.commands[ids,4:9])
