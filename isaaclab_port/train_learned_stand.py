"""Train the WTW actor on Stand and evaluate it before high-level training."""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from datetime import datetime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=1200)
    parser.add_argument('--num-envs', type=int, default=512)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    frozen = output / 'shared_initial.pt'
    shutil.copy2(checkpoint, frozen)
    shutil.copytree(root / 'isaaclab_port', output / 'source', ignore=shutil.ignore_patterns('__pycache__'))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='1', OMNI_KIT_ACCEPT_EULA='YES', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    for key in ('DISPLAY', 'WAYLAND_DISPLAY'):
        env.pop(key, None)
    state = dict(physical_gpu=1, supervisor_pid=os.getpid(), iterations=args.iterations,
                 num_envs=args.num_envs, source_checkpoint=str(checkpoint))

    def update(**changes):
        state.update(changes, updated_at=datetime.now().astimezone().isoformat())
        tmp = output / 'status.tmp'
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(output / 'status.json')
        print(json.dumps(state), flush=True)

    def execute(phase, args, folder):
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-B', '-u', 'isaaclab_port/run.py', '--device', 'cuda:0', '--viz', 'none',
                   '--terrain', 'flat', '--collision-only', '--startup-mode', 'blend', '--gait', 'trotting',
                   '--transition-method', 'tfgait', *args]
        log = folder / 'run.log'
        (folder / 'command.json').write_text(json.dumps(command, indent=2) + '\n')
        with log.open('w') as stream:
            child = subprocess.Popen(command, cwd=root, env=env, stdout=stream, stderr=subprocess.STDOUT)
            update(phase=phase, child_pid=child.pid, active_log=str(log))
            if child.wait():
                raise RuntimeError(f'{phase} failed. See {log}')

    def train(phase, count, iterations, folder):
        execute(phase, ['--mode', 'train', '--training-stage', 'flat-stand', '--checkpoint', str(frozen),
                        '--train-switches', '--train-gaits', 'six', '--startup-penalty-scale', '4',
                        '--actor-learning-rate', '0.000003', '--num-envs', str(count),
                        '--iterations', str(iterations), '--output', str(folder)], folder)
        sampling = json.loads((folder / 'transition_sampling.json').read_text())
        required = ('commanded_stops', 'commanded_restarts', 'cold_stand_resets', 'full_stand_environment_steps')
        if not all(sampling[key] for key in required):
            raise RuntimeError(f'Incomplete learned Stand event coverage: {folder}')
        return sampling

    try:
        train('smoke', 16, 20, output / 'smoke')
        trained = output / 'train'
        sampling = train('training_lowlevel', args.num_envs, args.iterations, trained)
        low = trained / 'latest.pt'
        base = ['--mode', 'adapt-play', '--enable-stand', '--transition-seconds', '.5',
                '--lowlevel-checkpoint', str(low), '--selector-reward', 'balanced']
        results = {'sampling': sampling, 'checkpoint': str(low), 'evaluations': {}}
        for name, speeds, extra in (
                ('cold_stand', ['0', '.7', '0', '.7'], ['--start-standing']),
                ('walk_stop_walk', ['.7', '0', '.9', '0'], [])):
            folder = output / 'evaluation' / name
            replay = folder / 'replay.csv'
            execute(name, base + ['--selector-baseline', 'stop-start', '--num-envs', '16', '--steps', '80',
                                 '--seed', '46', '--transition-trace', '--vx-schedule', *speeds,
                                 '--output', str(replay), *extra], folder)
            summary = json.loads(replay.with_suffix('.summary.json').read_text())
            if not summary['learned_stand']:
                raise RuntimeError('Evaluation did not activate learned Stand')
            with replay.open() as stream:
                rows = list(csv.DictReader(stream))
            with replay.with_suffix('.steps.csv').open() as stream:
                trace = list(csv.DictReader(stream))
            segments = []
            for i, speed in enumerate(speeds):
                settled = [r for r in rows if i*20+8 < int(r['decision']) <= (i+1)*20]
                support = [r for r in trace if i*4+1.6 < float(r['time_s']) <= (i+1)*4]
                segments.append(dict(speed=float(speed), stand_fraction=statistics.mean(r['active_gait']=='stand' for r in settled),
                    mean_abs_vx_error=statistics.mean(abs(float(r['vx'])-float(speed)) for r in settled),
                    mean_planar_speed=statistics.mean((float(r['vx'])**2+float(r['vy'])**2)**.5 for r in settled),
                    all_feet_fraction=statistics.mean(all(float(r[f'contact_{leg}'])>.5 for leg in ('fl','fr','rl','rr')) for r in support)))
            results['evaluations'][name] = dict(summary=summary, segments=segments)
        for speed in (.5, 1., 1.2):
            folder = output / 'evaluation' / f'moving_pairs_v{speed}'
            replay = folder / 'replay.csv'
            execute('checking_moving_pairs', base + ['--selector-baseline', 'pairs', '--num-envs', '30',
                    '--steps', '60', '--seed', '46', '--vx', str(speed), '--output', str(replay)], folder)
            results['evaluations'][folder.name] = json.loads(replay.with_suffix('.summary.json').read_text())
        (output / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
        update(phase='complete', child_pid=None, results=str(output/'results.json'))
    except Exception as exc:
        update(phase='failed', child_pid=None, reason=str(exc))
        raise


if __name__ == '__main__':
    main()
