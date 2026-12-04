"""Check released-policy actions, live contacts and inverted-pose termination."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from run import parse_args, frozen_wtw

args, launcher = parse_args()
app = launcher(args).app
try:
    import torch
    import warp as wp
    from pxr import Usd, UsdPhysics
    from go2_env import Go2Cfg, Go2Env, use_urdf

    with TemporaryDirectory(prefix="go2-control-check-") as temporary:
        cfg = Go2Cfg()
        cfg.scene.num_envs = 2
        cfg.sim.device = args.device
        cfg.training_stage = "flat-stage1"
        cfg.ground_contact_only = True
        use_urdf(cfg, args.urdf, Path(temporary), True)
        motor = torch.jit.load(str(args.motor_file), map_location=args.device).eval()
        env = Go2Env(cfg, [.8, 0., 0., 0., 3., .5, 0., 0., .5, .08, 0., 0., .25, .4, 0.], motor)
        try:
            policy = frozen_wtw(args)
            obs = env.reset()[0]
            forces = []
            direct = []
            velocities = []
            histories = []
            ground_forces = []
            with torch.no_grad():
                for step in range(150):
                    histories.append(obs["policy"][0].clone())
                    obs, _, _, _, _ = env.step(policy(obs))
                    forces.append(torch.stack([env.contacts[n].data.net_forces_w.torch[0, 0].clone()
                                               for n in env.foot_paths]))
                    direct.append(torch.stack([wp.to_torch(env.contacts[n].contact_view.get_net_contact_forces(dt=.005))[0].clone()
                                               for n in env.foot_paths]))
                    velocities.append(float(env.replay_state[0, 0]))
                    ground_forces.append(env.foot_forces()[0].clone())
                positions = env.robot.data.default_root_pose.torch.clone()
                foot_ids, _ = env.robot.find_bodies(env.foot_paths, preserve_order=True)
                live_feet = env.robot.data.body_pos_w.torch[0, foot_ids].cpu().tolist()
                live_base = env.robot.data.root_pos_w.torch[0].cpu().tolist()
                positions[:, :3] += env.terrain.env_origins
                # Isaac Lab 3 uses XYZW. Rotate env 0 by pi around x.
                positions[0, 3:7] = positions.new_tensor([1., 0., 0., 0.])
                env.robot.write_root_pose_to_sim_index(root_pose=positions)
                env.robot.write_root_velocity_to_sim_index(root_velocity=env.robot.data.default_root_vel.torch)
                _, reward, terminated, _, _ = env.step(policy(obs))
                assert bool(terminated[0]), "Inverted pose did not terminate"
                assert float(reward[0]) < 0., "Inverted pose received positive reward"
            data = torch.stack(forces)
            raw = torch.stack(direct)
            ground = torch.stack(ground_forces)
            result = dict(mean_vx_last_second=sum(velocities[-50:])/50,
                          contact_sensor_max=data.abs().amax(dim=0).cpu().tolist(),
                          direct_contact_max=raw.abs().amax(dim=0).cpu().tolist(),
                          contact_sensor_mean=data[-100:].mean(dim=0).cpu().tolist(),
                          ground_contact_mean=ground[-100:].mean(dim=0).cpu().tolist(),
                          ground_contact_duty=(ground[-100:, :, 2].abs()>1.).float().mean(dim=0).cpu().tolist(),
                          foot_world_positions=live_feet, base_world_position=live_base,
                          terrain_prims=[str(p.GetPath()) for p in Usd.PrimRange(env.sim.stage.GetPrimAtPath('/World/Ground'))],
                          terrain_colliders=[str(p.GetPath()) for p in Usd.PrimRange(env.sim.stage.GetPrimAtPath('/World/Ground')) if p.HasAPI(UsdPhysics.CollisionAPI)],
                          filter_counts={n:env.contacts[n].contact_view.filter_count for n in env.foot_paths},
                          sensor_bodies={n:env.contacts[n].body_names for n in env.foot_paths},
                          inverted_terminated=bool(terminated[0]), inverted_reward=float(reward[0]))
            output = args.output or Path("runs/isaaclab/control_diagnostic")
            output.mkdir(parents=True, exist_ok=True)
            torch.save(torch.stack(histories).cpu(), output/"released_rollout_histories.pt")
            (output/"physics_check.json").write_text(json.dumps(result,indent=2)+"\n")
            print("CONTROL_DIAGNOSTIC " + json.dumps(result), flush=True)
        finally:
            env.close()
finally:
    app.close()
