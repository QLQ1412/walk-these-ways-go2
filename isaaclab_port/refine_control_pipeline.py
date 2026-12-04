"""Validate complete starts and gait changes before retraining the selector."""
import argparse
import csv
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--blocks', type=int, default=3)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(exist_ok=True, parents=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='1', OMNI_KIT_ACCEPT_EULA='YES', OMP_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1')
    os.environ.pop('DISPLAY', None)
    os.environ.pop('WAYLAND_DISPLAY', None)
    state = {'supervisor_pid':os.getpid(), 'physical_gpu':1, 'highlevel_started':False}

    def update(**kw):
        state.update(kw, updated_at=datetime.datetime.now().astimezone().isoformat())
        p = output/'status.tmp'
        p.write_text(json.dumps(state,indent=2)+'\n')
        p.replace(output/'status.json')
        print(json.dumps(state),flush=True)

    def execute(cmd, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w') as stream:
            child = subprocess.Popen(cmd, cwd=root, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT)
            update(child_pid=child.pid, command=cmd, active_log=str(log))
            code = child.wait()
        if code:
            raise RuntimeError(f'Child exited {code}: {log}')

    base = [sys.executable,'-u','isaaclab_port/run.py','--device','cuda:0','--viz','none',
            '--collision-only','--startup-mode','blend','--terrain','flat']
    # These floors apply to the nominal Trot boot and hot gait transitions.
    # Recovery gaits are not required to boot directly from a static reset.
    floors = [.24,.24,.23,.19,.17,.22]

    def validate(checkpoint, folder):
        update(phase='validating_control', candidate=str(checkpoint))
        cold = folder/'cold_trot'
        execute(base + ['--mode','play','--checkpoint',str(checkpoint),'--training-stage','flat-stage1',
                        '--gait-suite','--eval-gaits','trotting','--num-envs','8','--steps','400',
                        '--vx','1.0','--seed','43','--output',str(cold)], folder/'cold.log')
        rows = list(csv.DictReader((cold/'trotting.csv').open()))
        cold_min = min(float(r['z']) for r in rows if float(r['time_s']) <= 2.5)
        cold_summary = json.loads((cold/'summary.json').read_text())[0]
        pairs = folder/'pairs.csv'
        execute(base + ['--mode','adapt-play','--lowlevel-checkpoint',str(checkpoint),
                        '--selector-baseline','pairs','--gait','trotting','--transition-seconds','.5',
                        '--selector-reward','balanced','--num-envs','30','--steps','60',
                        '--vx','1.0','--seed','43','--output',str(pairs)], folder/'pairs.log')
        rows = list(csv.DictReader(pairs.open()))
        summary = json.loads(pairs.with_suffix('.summary.json').read_text())
        violations = []
        for row in rows:
            t = int(row['decision']) * .2
            i = int(row['env'])
            source, target = i//5, i%5
            target += target >= source
            floor = min(floors[source],floors[target],floors[0])
            if t >= 2.5 and float(row['min_height']) < floor:
                violations.append({'env':i,'time':t,'source':source,'target':target,
                                   'height':float(row['min_height']),'floor':floor})
        passed = (cold_min >= .24 and cold_summary['total_falls'] == 0
                  and cold_summary['steady_vx_rmse'] <= .25
                  and summary['total_falls'] == 0 and summary['upright_within_45deg'] >= .99
                  and summary['steady_vx_rmse'] <= .25 and not violations)
        result = {'passed':passed,'candidate':str(checkpoint),'cold_trot_min_height':cold_min,
                  'cold_summary':cold_summary,'transition_summary':summary,
                  'height_violations':violations,'floors':floors,
                  'scope':'Trot boot and all 30 ordered hot gait pairs, flat, seed 43; not hardware certification'}
        (folder/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
        return result

    try:
        if args.wait_pid:
            update(phase='waiting_for_full_start_training',child_pid=args.wait_pid)
            proc = Path(f'/proc/{args.wait_pid}/cmdline')
            while proc.exists():
                try:
                    if b'isaaclab_port/run.py' not in proc.read_bytes():
                        break
                except OSError:
                    break
                time.sleep(5)
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        for block in range(args.blocks + 1):
            folder = output/f'control_check_{block:02d}'
            result = validate(checkpoint,folder)
            update(last_acceptance=str(folder/'acceptance.json'),control_passed=result['passed'])
            if result['passed']:
                break
            if block == args.blocks:
                update(phase='needs_lowlevel_revision',child_pid=None,
                       reason='Control validation failed; high-level training was not started')
                return
            train = output/f'transition_refine_{block:02d}'
            update(phase='training_lowlevel_transitions',block=block)
            execute(base + ['--mode','train','--training-stage','flat-start','--checkpoint',str(checkpoint),
                            '--train-gaits','six','--train-switches','--startup-penalty-scale','4',
                            '--actor-learning-rate','0.000003','--num-envs','512','--iterations','400',
                            '--output',str(train)], output/f'transition_refine_{block:02d}.log')
            checkpoint = train/'latest.pt'
        # Preserve the full controller contract alongside the actor parameters.
        import torch
        saved = torch.load(checkpoint,map_location='cpu',weights_only=False)
        saved.setdefault('infos',{})
        if saved['infos'] is None:
            saved['infos'] = {}
        saved['infos'].update(startup_mode='blend',source_checkpoint=str(checkpoint))
        frozen = output/'lowlevel.pt'
        torch.save(saved,frozen)
        shutil.copy2(folder/'acceptance.json',output/'control_acceptance.json')
        shutil.copytree(root/'isaaclab_port',output/'source',ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
        update(phase='training_highlevel',highlevel_started=True,lowlevel_checkpoint=str(frozen))
        cmd = [sys.executable,'-u','isaaclab_port/train_selector_pipeline.py','--output',str(output/'highlevel'),
               '--lowlevel-checkpoint',str(frozen),'--lowlevel-acceptance',str(output/'control_acceptance.json'),
               '--iterations','2000','--num-envs','128','--physical-gpu','1',
               '--startup-mode','blend','--transition-seconds','.5',
               '--terrain-profile','challenging','--selector-reward','balanced','--selector-entropy-coef','.04']
        execute(cmd,output/'highlevel_supervisor.log')
        update(phase='complete',child_pid=None,report=str(output/'highlevel/REPORT.md'))
    except BaseException as error:
        update(phase='failed',reason=str(error),child_pid=None)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
