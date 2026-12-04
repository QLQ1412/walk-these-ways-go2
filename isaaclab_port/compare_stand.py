"""Compare rule-based and actor-controlled Stand with scripted requests."""

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np


CASES = {
    'flat_stop_restart': ('flat', (.6, 0, .7, 0), False, ()),
    'flat_cold_stand': ('flat', (0, .6, 0, .7), True, ()),
    'rough_stop_restart': ('rough', (.6, 0, .7, 0), False, ()),
    'flat_lateral_impulse': ('flat', (.6, 0, .7, 0), False, (6.2, .35)),
}


def sustained_time(rows, mask, event_time):
    """Start of the first uninterrupted 0.30 s response at 50 Hz."""
    ticks = np.rint(rows['time_s'] / .02).astype(int)
    consecutive = 0
    for i, valid in enumerate(mask):
        if rows['terminated'][i] or rows['timeout'][i]:
            break
        if i and ticks[i] - ticks[i - 1] != 1:
            consecutive = 0
        consecutive = consecutive + 1 if valid else 0
        if consecutive == 15:
            return round(float(rows['time_s'][i - 14] - event_time), 3)
    return None


def measure(replay, speeds, impulse):
    summary = json.loads(replay.with_suffix('.summary.json').read_text())
    trace = np.genfromtxt(replay.with_suffix('.steps.csv'), delimiter=',', names=True)
    if not all(np.isfinite(trace[name]).all() for name in trace.dtype.names):
        raise RuntimeError(f'Non-finite evaluation data in {replay}')
    episodes = []
    for env_id in range(summary['num_envs']):
        rows = trace[trace['env'] == env_id]
        stops, restarts = [], []
        episode = dict(env=env_id, falls=int(rows['terminated'].sum()), resets=int((rows['terminated']+rows['timeout']).sum()),
                       stops=stops, restarts=restarts)
        for i, target in enumerate(speeds):
            begin, end = 4. * i, 4. * (i + 1)
            segment = rows[(rows['time_s'] > begin+1e-6) & (rows['time_s'] <= end+1e-6)]
            speed = np.hypot(segment['vx'], segment['vy'])
            support = sum(segment[f'contact_{leg}'] for leg in ('fl', 'fr', 'rl', 'rr'))
            if target == 0:
                stable = (speed <= .05) & (support >= 3) & (np.abs(segment['yaw_rate']) <= .10)
                settled = (segment['time_s'] > begin+1.6+1e-6)
                item = dict(segment=i, settle_s=sustained_time(segment, stable, begin))
                if impulse and begin < impulse[0] < end:
                    after = segment['time_s'] > impulse[0]+1e-6
                    item['recovery_s'] = sustained_time(segment[after], stable[after], impulse[0])
                if len(segment) and settled.any() and not (segment['terminated'] + segment['timeout']).any():
                    a = segment[settled]
                    item.update(mean_planar_speed=float(speed[settled].mean()),
                        four_foot_fraction=float((support[settled] == 4).mean()),
                        drift_m=float(np.hypot(a['world_x'][-1]-a['world_x'][0], a['world_y'][-1]-a['world_y'][0])),
                        positive_power_w=float(a['positive_joint_power_w'].mean()))
                stops.append(item)
            elif i and speeds[i-1] == 0:
                tracking = (abs(segment['vx'] - target) <= .15) & (abs(segment['vy']) <= .12)
                restarts.append(dict(segment=i, track_s=sustained_time(segment, tracking, begin)))
        episodes.append(episode)
    if sum(episode['falls'] for episode in episodes) != summary['total_falls']:
        raise RuntimeError(f'Fall count differs between summary and telemetry in {replay}')
    return episodes


def aggregate(episodes):
    stops = [stop for row in episodes for stop in row['stops']]
    restarts = [restart for row in episodes for restart in row['restarts']]
    pushes = [stop for stop in stops if 'recovery_s' in stop]

    def response(rows, key):
        values = [row[key] for row in rows if row[key] is not None]
        return dict(successes=len(values), total=len(rows), median_s=float(np.median(values)) if values else None)

    result = dict(trials=len(episodes), falls=sum(row['falls'] for row in episodes),
                  fall_free_trials=sum(not row['falls'] for row in episodes),
                  resets=sum(row['resets'] for row in episodes),
                  stop=response(stops, 'settle_s'), restart=response(restarts, 'track_s'),
                  impulse=response(pushes, 'recovery_s'))
    for key in ('mean_planar_speed', 'four_foot_fraction', 'drift_m', 'positive_power_w'):
        values = [row[key] for row in stops if key in row]
        result[key] = float(np.mean(values)) if values else None
    result['valid_stand_intervals'] = sum('drift_m' in row for row in stops)
    return result


def write_report(output, results):
    (output/'results.json').write_text(json.dumps(results, indent=2)+'\n')
    lines = ['# 规则 Stand 与底层学习 Stand 的对比', '',
             '两套底层使用相同的 Trot／Stand 命令、地形和种子。比较的是实际配置的整体效果，两套底层权重也有差异。', '',
             '| 场景 | 方法 | 全程未跌倒 | 跌倒次数 | 停稳 | 再启动达标 | 侧扰恢复 | 停止漂移 cm | 静止正机械功率 W |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, pair in results.items():
        for method, result in pair.items():
            def fraction(key):
                entry = result[key]
                return f'{entry["successes"]}/{entry["total"]}' if entry['total'] else '—'

            drift = f'{100 * result["drift_m"]:.2f}' if result['drift_m'] is not None else '—'
            power = f'{result["positive_power_w"]:.2f}' if result['positive_power_w'] is not None else '—'
            lines.append(f'| {name} | {method} | {result["fall_free_trials"]}/{result["trials"]} | {result["falls"]} | '
                         f'{fraction("stop")} | {fraction("restart")} | {fraction("impulse")} | {drift} | {power} |')
    lines.extend(['', '停稳和侧扰恢复要求连续 0.30 秒平面速度不超过 0.05 m/s、偏航角速度绝对值不超过 0.10 rad/s，且至少三足接触。',
                  '再启动要求连续 0.30 秒前向误差不超过 0.15 m/s，侧向速度绝对值不超过 0.12 m/s。'
                  '停止漂移和功率只统计没有在该段重置的站立窗口，功率为正关节机械功率。',
                  '先按各场景的跌倒和任务成功次数判断适用性，再比较漂移、恢复时间和功率。恢复时间中位数、四足接触率和每次运行的记录保存在结果数据中。', ''])
    (output/'REPORT.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lowlevel-run', type=Path, required=True)
    parser.add_argument('--rule-checkpoint', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'status.json').exists():
        parser.error('Use an unused output directory')
    low = args.lowlevel_run.resolve()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='1', OMNI_KIT_ACCEPT_EULA='YES',
               OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for key in ('DISPLAY', 'WAYLAND_DISPLAY'):
        env.pop(key, None)
    state = {'supervisor_pid': os.getpid(), 'physical_gpu': 1}

    def update(**values):
        state.update(values, updated_at=datetime.now().astimezone().isoformat())
        tmp = output/'status.tmp'
        tmp.write_text(json.dumps(state, indent=2)+'\n')
        tmp.replace(output/'status.json')

    try:
        files = {'rule_pd': args.rule_checkpoint.resolve(strict=True)}
        if not args.preflight:
            update(phase='waiting_for_lowlevel')
            while True:
                low_status = json.loads((low/'status.json').read_text())
                if low_status['phase'] == 'complete':
                    break
                if low_status['phase'] == 'failed' or not Path(f'/proc/{low_status["supervisor_pid"]}/cmdline').read_bytes():
                    raise RuntimeError(f'Learned Stand training ended before evaluation: {low_status}')
                time.sleep(20)
            files['learned'] = low/'train/latest.pt'
        checkpoints = {}
        for method, path in files.items():
            model = output/f'{method}.pt'
            shutil.copy2(path, model)
            checkpoints[method] = {'path': str(model), 'sha256': hashlib.sha256(model.read_bytes()).hexdigest()}
        (output/'checkpoints.json').write_text(json.dumps(checkpoints, indent=2)+'\n')
        results = {}
        cases = ('flat_lateral_impulse',) if args.preflight else CASES
        for case in cases:
            terrain, speeds, cold, impulse = CASES[case]
            results[case] = {}
            for method, checkpoint in checkpoints.items():
                pool = []
                for seed in ((47,) if args.preflight else (47, 48)):
                    folder = output/case/method/f'seed_{seed}'
                    folder.mkdir(parents=True)
                    replay = folder/'replay.csv'
                    command = [sys.executable, '-B', '-u', 'isaaclab_port/run.py', '--mode', 'adapt-play',
                        '--device', 'cuda:0', '--viz', 'none', '--terrain', terrain, '--terrain-profile', 'challenging',
                        '--terrain-level', '1', '--collision-only', '--startup-mode', 'blend', '--gait', 'trotting',
                        '--transition-method', 'tfgait', '--enable-stand', '--selector-baseline', 'stop-start',
                        '--selector-reward', 'balanced', '--transition-trace', '--num-envs', '2' if args.preflight else '16',
                        '--seed', str(seed), '--steps', '80', '--vx-schedule', *map(str, speeds),
                        '--output', str(replay), '--lowlevel-checkpoint', checkpoint['path']]
                    if cold:
                        command.append('--start-standing')
                    if impulse:
                        command.extend(['--lateral-impulse', *map(str, impulse)])
                    (folder/'command.json').write_text(json.dumps(command, indent=2)+'\n')
                    with (folder/'run.log').open('w') as log:
                        child = subprocess.Popen(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
                        update(phase='evaluating', case=case, method=method, seed=seed, child_pid=child.pid,
                               active_log=str(folder/'run.log'))
                        if child.wait():
                            raise RuntimeError(f'Simulation failed: {folder}/run.log')
                    summary = json.loads(replay.with_suffix('.summary.json').read_text())
                    if summary['learned_stand'] != (method == 'learned'):
                        raise RuntimeError(f'Incorrect Stand controller activated for {method}')
                    data = measure(replay, speeds, impulse)
                    (folder/'trial_metrics.json').write_text(json.dumps(data, indent=2)+'\n')
                    pool.extend(data)
                results[case][method] = aggregate(pool)
                write_report(output, results)
        update(phase='complete', child_pid=None, report=str(output/'REPORT.md'))
    except Exception as exc:
        update(phase='failed', child_pid=None, reason=str(exc))
        raise


if __name__ == '__main__':
    main()
