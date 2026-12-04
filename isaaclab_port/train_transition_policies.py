"""Equal-budget flat-ground training and pre/post evaluation for BGS/TFGait."""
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

from compare_transitions import analyse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=600)
    parser.add_argument('--num-envs',type=int,default=512)
    parser.add_argument('--physical-gpu',type=int,default=1)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    initial=out/'shared_initial.pt';shutil.copy2(args.checkpoint.resolve(),initial)
    shutil.copytree(root/'isaaclab_port',out/'source',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'isaaclab_port').glob('*.py')}
    (out/'manifest.json').write_text(json.dumps(dict(initial_checkpoint=str(args.checkpoint.resolve()),
        initial_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),source_sha256=hashes,
        physical_gpu=args.physical_gpu,iterations_per_method=args.iterations,num_envs=args.num_envs,
        environment_steps_per_method=args.iterations*24*args.num_envs,
        seed=42,actor_learning_rate=3e-6,stable_episode_fraction=.25),indent=2)+'\n')
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(args.physical_gpu),OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('DISPLAY',None);env.pop('WAYLAND_DISPLAY',None)
    state=dict(pid=os.getpid(),phase='starting',physical_gpu=args.physical_gpu,highlevel_started=False)
    def update(**kw):
        state.update(kw,updated_at=datetime.datetime.now().astimezone().isoformat())
        p=out/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(out/'status.json')
        print(json.dumps(state),flush=True)
    def execute(command,folder):
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'command.json').write_text(json.dumps(command,indent=2)+'\n')
        for name,digest in hashes.items():
            if hashlib.sha256((root/'isaaclab_port'/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError(f'Source changed during experiment: {name}')
        with (folder/'run.log').open('w') as stream:
            child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            update(child_pid=child.pid,active_log=str(folder/'run.log'))
            code=child.wait()
        if code:raise RuntimeError(f'Child exited {code}: {folder/"run.log"}')
        update(child_pid=None)
    base=[sys.executable,'-B','-u','isaaclab_port/run.py','--device','cuda:0','--viz','none','--collision-only',
          '--startup-mode','blend','--terrain','flat','--gait','trotting']
    results={}
    def evaluate(method,checkpoint,split,speeds,dwell,steps):
        rows=[]
        for speed in speeds:
            folder=out/method/'evaluation'/f'{split}_v{speed:.1f}'
            update(phase='evaluating',method=method,split=split,speed=speed)
            execute(base+['--mode','adapt-play','--lowlevel-checkpoint',str(checkpoint),
                '--transition-method',method,'--transition-seconds','.5','--transition-warmup-seconds','2.6',
                '--transition-trace','--selector-reward','balanced','--selector-baseline','pairs',
                '--pair-dwell-times',*map(str,dwell),'--pair-max-switches','2','--num-envs','90',
                '--steps',str(steps),'--vx',str(speed),'--seed','43','--output',str(folder/'replay.csv')],folder)
            result=analyse(folder/'replay.steps.csv',dwell);result['speed']=speed
            (folder/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');rows.append(result)
        return dict(protocols=sum(x['protocols'] for x in rows),
            fall_free_protocols=sum(x['fall_free_protocols'] for x in rows),
            falls=sum(x['total_falls'] for x in rows),
            timeouts=sum(x['total_timeouts'] for x in rows),
            cases=[{k:v for k,v in x.items() if k not in ('events','per_protocol')} for x in rows])
    def report():
        (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        text=['# 平地底层：稳定步态与切换联合训练\n',
            '两分支从同一权重开始，各使用 512 环境、600 次 PPO 更新、相同种子与学习率。具体运行参数以 manifest.json 和各 command.json 为准。\n',
            '每回合 16 秒，从 Trot 起步；25% 回合在第一次请求后保持一个步态，其余回合每 2–4 秒随机切到不同步态。第一次请求在 2.6–3.6 秒，完整保留起步接管。速度命令每 3–5 秒更新，0.02–0.5 秒线性变速。\n',
            '| 方法 | 训练前跌倒 /270 组 | 训练后跌倒 /270 组 | 保留速度与时刻跌倒 /270 组 |\n',
            '|---|---|---|---|\n']
        for m,r in results.items():
            text.append(f"| {m} | {r['before']['falls']} | {r.get('after',{}).get('falls','进行中')} | {r.get('heldout',{}).get('falls','进行中')} |\n")
        text+=['\n训练前后使用同一测试序列：速度 0.5/1.0/1.2 m/s、首次切换时间 3.6/4.0/4.4 s。保留测试使用 0.6/0.9/1.1 m/s 和 3.8/4.2/4.6 s。训练后的策略权重不同，第一次切换前的状态不要求与训练前相同；这些差异也是完整策略效果的一部分。两分支的总训练步数相同，因跌倒导致的重置不同，具体命令轨迹不保证逐帧相同。\n',
            '\n没有启动高层训练。完整原始轨迹、采样覆盖、冷启动检查和实际配置均保留；只有零跌倒、起步高度和跟踪指标同时通过，才能作为下一阶段的底层候选。\n']
        (out/'REPORT.md').write_text(''.join(text))
    try:
        comparison = Path('go2_transition_compare_20261203/matched_entry/aggregate.json')
        old = root/'runs/isaaclab'/comparison
        if not old.is_file():
            old = root/'runs/isaaclab_archive'/comparison
        previous=json.loads(old.read_text())['methods']
        for method in ('bgs','tfgait'):
            results[method]={'before':{'protocols':previous[method]['protocols'],'falls':previous[method]['falls'],
                'fall_free_protocols':previous[method]['fall_free_protocols']}}
        report()
        # Test actual >2.6 s rollouts and a PPO save/reload before long training.
        for method in ('bgs','tfgait'):
            update(phase='smoke_training',method=method)
            folder=out/method/'smoke'
            execute(base+['--mode','train','--training-stage','flat-transition','--checkpoint',str(initial),
                '--transition-method',method,'--train-switches','--train-gaits','six',
                '--startup-penalty-scale','4','--actor-learning-rate','0.000003','--num-envs','16',
                '--iterations','12','--seed','42','--output',str(folder)],folder)
            sampling=json.loads((folder/'transition_sampling.json').read_text())
            if sampling['total_switches']<1:raise RuntimeError(f'{method}: no actual switch in smoke rollout')
            # Load smoke checkpoint in a short closed-loop run.
            execute(base+['--mode','adapt-play','--lowlevel-checkpoint',str(folder/'latest.pt'),
                '--transition-method',method,'--selector-baseline','cycle','--num-envs','4','--steps','20',
                '--vx','1.0','--output',str(folder/'reload/replay.csv')],folder/'reload')
        for method in ('bgs','tfgait'):
            update(phase='training_lowlevel',method=method,iterations=args.iterations)
            folder=out/method/'train'
            execute(base+['--mode','train','--training-stage','flat-transition','--checkpoint',str(initial),
                '--transition-method',method,'--train-switches','--train-gaits','six','--train-stable-fraction','.25',
                '--train-dwell','2','4','--startup-penalty-scale','4','--actor-learning-rate','0.000003',
                '--num-envs',str(args.num_envs),'--iterations',str(args.iterations),'--seed','42','--output',str(folder)],folder)
            sampling=json.loads((folder/'transition_sampling.json').read_text())
            if sampling['ordered_pairs_observed']!=30:raise RuntimeError(f'{method}: incomplete transition coverage')
            results[method]['sampling']=sampling
            checkpoint=folder/'latest.pt'
            update(phase='checking_cold_start',method=method)
            cold=out/method/'evaluation/cold_trot'
            execute(base+['--mode','play','--checkpoint',str(checkpoint),'--training-stage','flat-stage1',
                '--gait-suite','--eval-gaits','trotting','--num-envs','8','--steps','400','--vx','1.0',
                '--seed','43','--output',str(cold)],cold)
            import csv
            cold_summary=json.loads((cold/'summary.json').read_text())[0]
            cold_rows=list(csv.DictReader((cold/'trotting.csv').open()))
            cold_min=min(float(r['z']) for r in cold_rows if float(r['time_s'])<=2.5)
            results[method]['cold_start']={'min_height_first_2p5_s':cold_min,'summary':cold_summary}
            results[method]['after']=evaluate(method,checkpoint,'same',[.5,1.,1.2],[3.6,4.,4.4],66)
            report()
            results[method]['heldout']=evaluate(method,checkpoint,'heldout',[.6,.9,1.1],[3.8,4.2,4.6],69)
            results[method]['accepted']=(cold_min>=.24 and cold_summary['total_falls']==0 and cold_summary['steady_vx_rmse']<=.25
                and results[method]['after']['falls']==0 and results[method]['heldout']['falls']==0
                and all(c['steady_vx_rmse']<=.25 for c in results[method]['after']['cases']+results[method]['heldout']['cases']))
            report()
        update(phase='complete',child_pid=None,report=str(out/'REPORT.md'),
            accepted={m:r['accepted'] for m,r in results.items()})
    except BaseException as exc:
        update(phase='failed',reason=str(exc),child_pid=None)
        traceback.print_exc();raise


if __name__=='__main__':main()
