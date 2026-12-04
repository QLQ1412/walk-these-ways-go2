"""Train a fresh selector over an accepted frozen low-level policy and record demos."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from csv import DictReader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lowlevel-checkpoint', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=2000)
    parser.add_argument('--num-envs', type=int, default=128)
    parser.add_argument('--smoke-only', action='store_true')
    parser.add_argument('--physical-gpu', type=int, default=1)
    parser.add_argument('--terrain-profile', choices=['standard','challenging'], default='standard')
    parser.add_argument('--selector-reward', choices=['paper','legacy','balanced','physical'],
                        help='Defaults to paper with --enable-stand and legacy otherwise.')
    parser.add_argument('--transition-seconds', type=float, default=.1)
    parser.add_argument('--transition-method', choices=['fixed','bgs','tfgait'], default='fixed')
    parser.add_argument('--enable-stand', action='store_true')
    parser.add_argument('--selector-entropy-coef', type=float, default=.01)
    parser.add_argument('--startup-mode', choices=['legacy','blend','history'], default='legacy')
    parser.add_argument('--lowlevel-acceptance', type=Path)
    args = parser.parse_args()
    if args.selector_reward is None:
        args.selector_reward = 'paper' if args.enable_stand else 'legacy'
    if args.physical_gpu < 0:
        parser.error('GPU index must be nonnegative')
    if args.enable_stand and (args.transition_method == 'fixed' or args.selector_reward == 'legacy'):
        parser.error('Stand requires BGS/TFGait and paper, balanced or physical rewards')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.physical_gpu)
    os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
    os.environ.pop('DISPLAY', None)
    os.environ.pop('WAYLAND_DISPLAY', None)
    if args.lowlevel_acceptance and not json.loads(args.lowlevel_acceptance.read_text()).get('passed'):
        parser.error('Low-level start and transition acceptance must pass first')
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    checkpoint = args.lowlevel_checkpoint.resolve()
    if not checkpoint.is_file() or min(args.iterations, args.num_envs) < 1:
        parser.error('Require an existing low-level checkpoint and positive counts')
    if (output/'status.json').exists():
        parser.error('Use a new output directory')
    output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root/'isaaclab_port', output/'source', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(checkpoint, output/'lowlevel.pt')
    checkpoint = output/'lowlevel.pt'
    state = dict(supervisor_pid=os.getpid(), physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                 lowlevel_checkpoint=str(checkpoint), lowlevel_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                 target_iterations=args.iterations, num_envs=args.num_envs, terrain='mixed flat and random height field',
                 hold_steps=10, phase='starting', smoke_only=args.smoke_only)
    state.update(terrain_profile=args.terrain_profile, selector_reward=args.selector_reward,
                 transition_seconds=args.transition_seconds, startup_mode=args.startup_mode,
                 transition_method=args.transition_method, enable_stand=args.enable_stand,
                 action_count=7 if args.enable_stand else 6,
                 observation_dim=54 if args.enable_stand else 52 if args.transition_seconds > .100001 or args.transition_method != 'fixed' else 45)

    def update(**values):
        state.update(values)
        state['updated_at'] = datetime.datetime.now().astimezone().isoformat()
        temp = output/'status.tmp'
        temp.write_text(json.dumps(state, indent=2)+'\n')
        temp.replace(output/'status.json')
        print(json.dumps(state), flush=True)

    base = [sys.executable, '-u', 'isaaclab_port/run.py', '--device', 'cuda:0', '--viz', 'none',
            '--gait', 'trotting', '--vx', '1.0', '--lowlevel-checkpoint', str(checkpoint),
            '--terrain-profile',args.terrain_profile,'--selector-reward',args.selector_reward,
            '--transition-method',args.transition_method,
            '--transition-seconds',str(args.transition_seconds),'--startup-mode',args.startup_mode,
            '--selector-entropy-coef',str(args.selector_entropy_coef)]
    schedule = ['0.5','0','0.8','1.2'] if args.enable_stand else ['0.5','0.8','1.2','0.5']
    physical = args.selector_reward == 'physical'
    if physical and args.enable_stand:
        schedule = ['0.55','0','1.15','0.65']
    if args.enable_stand:
        base += ['--enable-stand']

    def execute(command, log, required):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w') as stream:
            child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            update(child_pid=child.pid, active_log=str(log), command=command)
            result = child.wait()
        if result or any(not p.is_file() for p in required):
            raise RuntimeError(f'Process failed or missing output: {log} (exit={result})')

    def evaluate(label, terrain, selector=None, baseline='trained', video=False, terrain_level=1,
                 speed_schedule=None, seed=None):
        folder = output/'evaluation'/label/terrain
        csv = folder/'replay.csv'
        variable = video or args.terrain_profile == 'challenging' or args.enable_stand
        speeds = schedule if speed_schedule is None else speed_schedule
        seed = seed if seed is not None else (44 if video else 43)
        command = base + ['--mode', 'adapt-play', '--terrain', terrain, '--steps', '80' if variable else '100',
                          '--num-envs', '1' if video else '16', '--output', str(csv), '--selector-baseline', baseline,
                          '--seed', str(seed)]
        if variable:
            command += ['--vx-schedule',*speeds,'--speed-segment-seconds','4']
        if selector:
            command += ['--selector-checkpoint', str(selector)]
        if video:
            command += ['--video-dir', str(folder/'videos')]
            if terrain == 'rough':
                command += ['--terrain-column', '5', '--terrain-level', '1']
        else:
            command += ['--collision-only']
        if args.terrain_profile == 'challenging' and terrain == 'rough':
            command += ['--terrain-level',str(terrain_level)]
        required = [csv.with_suffix('.summary.json')]
        if video:
            required += [folder/'videos/selector.mp4']
        execute(command, folder/'replay.log', required)
        result = json.loads(required[0].read_text())
        if args.enable_stand:
            from collections import Counter
            with csv.open(newline='') as stream:
                records = list(DictReader(stream))
            segments = []
            moving_cot = []
            for i, speed in enumerate(speeds):
                # Ignore the first 1.6 s of each segment for settled-gait scores.
                rows = [row for row in records if i*20+8 < int(row['decision']) <= (i+1)*20]
                gait_counts = Counter(row['active_gait'] for row in rows)
                requests = Counter(row['selected_gait'] for row in rows)
                if float(speed) > 0.:
                    moving_cot.extend(float(row['cot']) for row in rows if row['done'] == '0')
                segments.append(dict(speed=float(speed), active_gaits=dict(gait_counts),
                    requested_gaits=dict(requests),
                    stand_fraction=gait_counts['stand']/len(rows),
                    mean_abs_speed_error=sum(abs(float(row['vx'])-float(speed)) for row in rows)/len(rows)))
            result['segments'] = segments
            result['moving_mean_cot'] = sum(moving_cot)/len(moving_cot) if moving_cot else None
            (folder/'segment_metrics.json').write_text(json.dumps(segments, indent=2)+'\n')
        return result

    try:
        update(phase='smoke_training')
        smoke = output/'smoke'
        execute(base + ['--mode','adapt-train','--terrain','rough','--num-envs','8','--iterations','1',
                        '--collision-only','--output',str(smoke)], output/'smoke.log', [smoke/'latest.pt'])
        if not args.enable_stand or args.smoke_only:
            update(phase='smoke_recording')
        # Stand has a separate scripted stop/restart preflight. Its full
        # recordings are made from the selected checkpoint after training.
        smoke_terrains = ['flat','rough'] if not args.enable_stand or args.smoke_only else []
        for terrain in smoke_terrains:
            folder = output/'smoke_video'/terrain
            cmd = base + ['--mode','adapt-play','--terrain',terrain,'--num-envs','1','--steps','10',
                          '--selector-checkpoint',str(smoke/'latest.pt'),'--video-dir',str(folder/'videos'),
                          '--output',str(folder/'replay.csv')]
            if terrain == 'rough':
                cmd += ['--terrain-column','5','--terrain-level','1']
            execute(cmd, folder/'replay.log', [folder/'videos/selector.mp4',folder/'replay.summary.json'])
        if args.smoke_only:
            update(phase='smoke_complete', child_pid=None)
            return
        update(phase='training')
        train = output/'train'
        execute(base + ['--mode','adapt-train','--terrain','rough','--num-envs',str(args.num_envs),
                        '--iterations',str(args.iterations),'--collision-only','--output',str(train)],
                output/'train.log', [train/'latest.pt'])
        update(phase='evaluating')
        candidates = [train/'initial.pt']
        candidates += sorted(train.glob('model_*.pt'), key=lambda p:int(p.stem.split('_')[-1]))[5::5]
        candidates += [train/'latest.pt']
        comparisons = []
        best = None
        for index, candidate in enumerate(dict.fromkeys(candidates)):
            results = {terrain:evaluate(f'candidate_{index:02d}', terrain, candidate) for terrain in ['flat','rough']}
            score = sum(10*r['total_falls']/r['num_envs'] + (r['steady_vx_rmse'] if r['steady_vx_rmse'] is not None else 10.)
                        + .5*(r['steady_yaw_rmse'] if r['steady_yaw_rmse'] is not None else 10.) + 2*r['heading_rmse']
                        + 5*(1-r['upright_within_45deg']) for r in results.values())
            if physical and args.enable_stand:
                score = sum(10*r['total_falls']/r['num_envs']
                            + 2*(r['steady_vx_rmse'] if r['steady_vx_rmse'] is not None else 10.)
                            + .5*(r['steady_vy_rmse'] if r['steady_vy_rmse'] is not None else 10.)
                            + .15*(r['steady_yaw_rmse'] if r['steady_yaw_rmse'] is not None else 10.)
                            + .30*r['heading_rmse'] + .08*(r['moving_mean_cot'] if r['moving_mean_cot'] is not None else 8.)
                            for r in results.values())
            elif args.enable_stand:
                score += sum((.5*(1.-s['stand_fraction']) + s['mean_abs_speed_error']) if s['speed'] == 0.
                             else s['stand_fraction'] for r in results.values() for s in r['segments'])
            comparisons.append(dict(checkpoint=str(candidate), score=score, results=results))
            if best is None or score < best['score']:
                best = comparisons[-1]
            (output/'checkpoint_comparison.json').write_text(json.dumps(comparisons,indent=2)+'\n')
        shutil.copy2(best['checkpoint'], output/'best.pt')
        update(phase='baseline_evaluation', selected_checkpoint=str(output/'best.pt'), selected_score=best['score'])
        baselines = {terrain:evaluate('fixed_trot',terrain,baseline='trot') for terrain in ['flat','rough']}
        (output/'baseline_comparison.json').write_text(json.dumps(baselines,indent=2)+'\n')
        run_baselines = {terrain:evaluate('fixed_run',terrain,baseline='run') for terrain in ['flat','rough']}
        (output/'run_baseline_comparison.json').write_text(json.dumps(run_baselines,indent=2)+'\n')
        if args.enable_stand:
            stop_baselines = {terrain:evaluate('trot_stand',terrain,baseline='stop-start') for terrain in ['flat','rough']}
            (output/'stop_start_baseline_comparison.json').write_text(json.dumps(stop_baselines,indent=2)+'\n')
        if physical and args.enable_stand:
            update(phase='heldout_speed_evaluation')
            holdout = {terrain:evaluate('heldout_speed',terrain,output/'best.pt',
                                      speed_schedule=['0','0.65','1.1','0.5'],seed=45) for terrain in ['flat','rough']}
            (output/'heldout_speed_results.json').write_text(json.dumps(holdout,indent=2)+'\n')
        if args.terrain_profile == 'challenging':
            update(phase='hardest_terrain_comparison')
            recovery = {'trained':evaluate('hardest_trained','rough',output/'best.pt',terrain_level=3)}
            for gait in ['trotting','running','bounding','pronking','limping','hopping']:
                recovery[gait] = evaluate('hardest_'+gait,'rough',baseline=gait,terrain_level=3)
            (output/'recovery_comparison.json').write_text(json.dumps(recovery,indent=2)+'\n')
        update(phase='recording_demos')
        videos = {terrain:evaluate('demos',terrain,output/'best.pt',video=True) for terrain in ['flat','rough']}
        # Decode every frame before reporting recording completion.
        import imageio.v2 as imageio
        validation = []
        for terrain in videos:
            video = output/'evaluation/demos'/terrain/'videos/selector.mp4'
            reader = imageio.get_reader(video)
            metadata = reader.get_meta_data()
            count = sum(1 for _ in reader)
            reader.close()
            if count != 400 or metadata['fps'] != 25:
                raise RuntimeError(f'Unexpected demo format: {video}')
            validation.append(dict(terrain=terrain,frames=count,fps=metadata['fps'],size=metadata['size']))
        (output/'video_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
        lines = ['# 高层步态选择训练与 Demo','',
                 f'底层冻结模型 SHA-256：`{state["lowlevel_sha256"]}`。高层从头训练 {args.iterations} 次 PPO 更新，'
                 f'{args.num_envs} 个环境，物理 GPU 1；地形为平地与随机高度场混合。',
                 f'每 0.2 秒从 {state["action_count"]} 种步态动作中选择。运动步态使用 {args.transition_method} 过渡。'
                 + ('训练命令包含停车和原地转向。Stand 通过 Trot 减速和再起步。' if args.enable_stand else ''),'',
                 '训练种子为 42，量化评估用种子 43 生成另一组地形，视频用种子 44；避免仅在训练时的同一高度场上检查。','',
                 '## 独立评估','', '| 场景 | 策略 | 失稳次数 | vx RMSE | body yaw RMSE | 航向 RMSE (rad) | 直立比例 |',
                 '|---|---|---:|---:|---:|---:|---:|']
        for terrain in ['flat','rough']:
            for label,r in [('选中模型',best['results'][terrain]),('固定 Trot',baselines[terrain])]:
                vx = f'{r["steady_vx_rmse"]:.3f}' if r['steady_vx_rmse'] is not None else '无稳态样本'
                yaw = f'{r["steady_yaw_rmse"]:.3f}' if r['steady_yaw_rmse'] is not None else '无稳态样本'
                lines.append(f'| {terrain} | {label} | {r["total_falls"]} | {vx} | {yaw} | {r["heading_rmse"]:.3f} | {r["upright_within_45deg"]:.1%} |')
        if physical and args.enable_stand:
            lines += ['', '训练使用真实速度误差、姿态、接触和机械能耗。训练、模型选择和回放都未按速度指定步态。', '',
                      '| 地形 | 速度指令 m/s | 稳定窗口内的主要请求 | 占比 | 实际主要步态 | 占比 |',
                      '|---|---:|---|---:|---|---:|']
            for terrain,result in holdout.items():
                for segment in result['segments']:
                    names = []
                    for field in ('requested_gaits','active_gaits'):
                        counts = segment[field]
                        name = max(counts,key=counts.get)
                        names.extend((name, f'{counts[name]/sum(counts.values()):.1%}'))
                    lines.append(f'| {terrain} | {segment["speed"]} | {" | ".join(names)} |')
        lines += ['', '模型按两种地形上的运动质量联合评分选择。详细记录见 `checkpoint_comparison.json`。'
                  '若选择了初始化模型或未优于固定 Trot，对应训练改进不能认定为通过。所有评估保持失败与重置，不挑选成功片段。','',
                  '## 网格背景视频','',
                  '[平地 16 秒变速 Demo](evaluation/demos/flat/videos/selector.mp4)',
                  '[粗糙地形 16 秒变速 Demo](evaluation/demos/rough/videos/selector.mp4)','',
                  f'视频速度依次为 {"、".join(schedule)} m/s，每段 4 秒，步态由高层自主选择。'
                  + ('量化评估也使用同一变速命令，并增加固定 Run 对照。' if args.terrain_profile=='challenging' else '上述量化评估仍使用固定 1.0 m/s。'),
                  '粗糙地形视频显式选用第 5 列高度场，避免单机器人默认落到平地列；网格材质投影在真实粗糙网格上，碰撞形状不变。'
                  '画面包含当前选择的步态、目标/实际速度和偏航。视频用于检查实际行为，不能替代量化评估或真机验证。']
        (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
        update(phase='complete', child_pid=None, report=str(output/'REPORT.md'), demo_summaries=videos,
               improved_over_initial=best['score'] < comparisons[0]['score'],
               selected_initial_model=best['checkpoint']==str(train/'initial.pt'))
    except BaseException as error:
        update(phase='failed', reason=str(error), child_pid=None)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
