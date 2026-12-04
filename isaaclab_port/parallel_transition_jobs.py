"""Adopt live transition jobs and evaluate both branches concurrently on GPU 1."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

from compare_transitions import analyse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];out=args.output.resolve()
    adoption=json.loads((out/'parallel_adoption.json').read_text())
    manifest=json.loads((out/'manifest.json').read_text())
    lock=threading.RLock()
    state=dict(pid=os.getpid(),phase='parallel_running',execution='parallel',physical_gpu=1,
        highlevel_started=False,branches=adoption['branches'])
    results=json.loads((out/'results.json').read_text())
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',OMNI_KIT_ACCEPT_EULA='YES',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    env.pop('DISPLAY',None);env.pop('WAYLAND_DISPLAY',None)
    def update(method=None,**kw):
        with lock:
            if method:state['branches'][method].update(kw)
            else:state.update(kw)
            state['updated_at']=datetime.datetime.now().astimezone().isoformat()
            p=out/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(out/'status.json')
    def report():
        with lock:
            p=out/'results.tmp';p.write_text(json.dumps(results,indent=2)+'\n');p.replace(out/'results.json')
            lines=['# 平地底层：稳定步态与切换联合训练\n',
                'BGS 与 TFGait 从同一检查点各训练 600 次更新、512 环境。任务现为并行调度，全部绑定物理 GPU 1；不重启已完成或进行中的训练。\n',
                '每回合 16 秒，从 Trot 起步；25% 回合在首次请求后保持同一步态，75% 回合每 2–4 秒随机切到不同步态。首次请求为 2.6–3.6 秒，变速间隔 3–5 秒，速度渐变时长 0.02–0.5 秒。实际参数与采样统计见各分支配置。\n',
                '| 方法 | 训练前跌倒 /270 组 | 训练后跌倒 /270 组 | 保留条件跌倒 /270 组 |\n','|---|---|---|---|\n']
            for m,r in results.items():
                lines.append(f"| {m} | {r['before']['falls']} | {r.get('after',{}).get('falls','进行中')} | {r.get('heldout',{}).get('falls','进行中')} |\n")
            lines+=['\n原条件速度 0.5/1.0/1.2 m/s，首次切换时间 3.6/4.0/4.4 s；保留条件速度 0.6/0.9/1.1 m/s，首次切换时间 3.8/4.2/4.6 s。每环境两次热切换。训练后策略权重不同，不要求首次切换前状态与旧策略完全相同。\n',
                '\n未启动高层训练。训练前后比较、冷启动和实际采样覆盖均独立记录，零跌倒、起步高度及跟踪指标全部通过才标记为候选。并行训练使用相同总步数与采样分布；不会宣称两种方法逐帧轨迹相同或并行运行具有独立 GPU 的吞吐。\n']
            (out/'REPORT.md').write_text(''.join(lines))
    def wait_existing(method,pid):
        if not pid:return
        while True:
            proc=Path(f'/proc/{pid}')
            try:
                stat=(proc/'stat').read_text().split(') ',1)[1].split()[0]
                if stat=='Z':break
                command=(proc/'cmdline').read_bytes()
                if b'isaaclab_port/run.py' not in command or str(out/method).encode() not in command:
                    raise RuntimeError(f'Adopted PID {pid} is not the expected {method} job')
            except FileNotFoundError:break
            log=Path(state['branches'][method].get('active_log') or out/method/'train/run.log')
            if log.exists():
                iterations=re.findall(r'Learning iteration\s+(\d+)/(\d+)',log.read_text(errors='replace'))
                if iterations:update(method,iteration=int(iterations[-1][0]),iterations=int(iterations[-1][1]))
            time.sleep(5)
        update(method,child_pid=None)
    def check_source():
        for name,digest in manifest['source_sha256'].items():
            if hashlib.sha256((root/'isaaclab_port'/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError(f'Training/evaluation source changed: {name}')
    def execute(method,command,folder):
        check_source();folder.mkdir(parents=True,exist_ok=True)
        (folder/'command.json').write_text(json.dumps(command,indent=2)+'\n')
        with (folder/'run.log').open('w') as stream:
            child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            update(method,child_pid=child.pid,active_log=str(folder/'run.log'))
            code=child.wait()
        update(method,child_pid=None)
        if code:raise RuntimeError(f'{method} child exited {code}: {folder/"run.log"}')
    base=[sys.executable,'-B','-u','isaaclab_port/run.py','--device','cuda:0','--viz','none','--collision-only',
        '--startup-mode','blend','--terrain','flat','--gait','trotting']
    def evaluate(method,checkpoint,split,speeds,dwell,steps):
        cases=[]
        for speed in speeds:
            folder=out/method/'evaluation'/f'{split}_v{speed:.1f}'
            update(method,phase='evaluating',split=split,speed=speed)
            if not (folder/'replay.summary.json').is_file():
                execute(method,base+['--mode','adapt-play','--lowlevel-checkpoint',str(checkpoint),
                    '--transition-method',method,'--transition-seconds','.5','--transition-warmup-seconds','2.6',
                    '--transition-trace','--selector-reward','balanced','--selector-baseline','pairs',
                    '--pair-dwell-times',*map(str,dwell),'--pair-max-switches','2','--num-envs','90',
                    '--steps',str(steps),'--vx',str(speed),'--seed','43','--output',str(folder/'replay.csv')],folder)
            result=analyse(folder/'replay.steps.csv',dwell);result['speed']=speed
            (folder/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');cases.append(result)
        return dict(protocols=sum(r['protocols'] for r in cases),fall_free_protocols=sum(r['fall_free_protocols'] for r in cases),
            falls=sum(r['total_falls'] for r in cases),timeouts=sum(r['total_timeouts'] for r in cases),
            cases=[{k:v for k,v in r.items() if k not in ('events','per_protocol')} for r in cases])
    def branch(method):
        try:
            initial=adoption['branches'][method]
            update(method,phase=initial['phase'],active_log=initial.get('active_log') or str(out/method/'train/run.log'))
            wait_existing(method,initial['child_pid'])
            checkpoint=out/method/'train/latest.pt'
            sampling=json.loads((out/method/'train/transition_sampling.json').read_text())
            if sampling['ordered_pairs_observed']!=30:raise RuntimeError('Incomplete 30-pair training coverage')
            import torch
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
            iteration=saved.get('iter',saved.get('iteration',-1))
            if iteration<manifest['iterations_per_method']-1:raise RuntimeError(f'Incomplete checkpoint iteration {iteration}')
            if not all(torch.isfinite(t).all() for t in saved['actor_state_dict'].values() if t.is_floating_point()):
                raise RuntimeError('Non-finite actor parameters')
            del saved
            with lock:results[method]['sampling']=sampling
            update(method,phase='checking_cold_start',iteration=manifest['iterations_per_method'],iterations=manifest['iterations_per_method'])
            cold=out/method/'evaluation/cold_trot'
            if not (cold/'summary.json').is_file():
                execute(method,base+['--mode','play','--checkpoint',str(checkpoint),'--training-stage','flat-stage1',
                    '--gait-suite','--eval-gaits','trotting','--num-envs','8','--steps','400','--vx','1.0',
                    '--seed','43','--output',str(cold)],cold)
            summary=json.loads((cold/'summary.json').read_text())[0]
            rows=list(csv.DictReader((cold/'trotting.csv').open()))
            minimum=min(float(r['z']) for r in rows if float(r['time_s'])<=2.5)
            with lock:results[method]['cold_start']={'min_height_first_2p5_s':minimum,'summary':summary}
            after=evaluate(method,checkpoint,'same',[.5,1.,1.2],[3.6,4.,4.4],66)
            with lock:results[method]['after']=after
            report()
            heldout=evaluate(method,checkpoint,'heldout',[.6,.9,1.1],[3.8,4.2,4.6],69)
            accepted=(minimum>=.24 and summary['total_falls']==0 and summary['steady_vx_rmse']<=.25
                and after['falls']==heldout['falls']==0
                and all(c['steady_vx_rmse']<=.25 for c in after['cases']+heldout['cases']))
            with lock:results[method].update(heldout=heldout,accepted=accepted)
            report();update(method,phase='complete',accepted=accepted,child_pid=None)
        except BaseException as exc:
            update(method,phase='failed',reason=str(exc),child_pid=None)
            traceback.print_exc();raise
    (out/'parallel_execution.json').write_text(json.dumps(dict(
        controller=str(Path(__file__).resolve()),controller_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        adopted_jobs=adoption,physical_gpu=1),indent=2)+'\n')
    update();report()
    failed=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks={pool.submit(branch,m):m for m in ('bgs','tfgait')}
        for task in as_completed(tasks):
            try:task.result()
            except BaseException as exc:failed.append((tasks[task],str(exc)))
    update(phase='failed' if failed else 'complete',errors=failed,report=str(out/'REPORT.md'))


if __name__=='__main__':main()
