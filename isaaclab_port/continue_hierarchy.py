"""Validate the heading correction, record low-level demos, then train the selector."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from validate_gait_suite import validate


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--wait-log',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--refinement-updates',type=int,default=150)
    parser.add_argument('--physical-gpu',type=int,default=1)
    parser.add_argument('--reuse-evaluation',type=Path,help='Reuse telemetry from the exact same candidate and physics configuration.')
    args=parser.parse_args()
    if args.physical_gpu < 0:parser.error('GPU index must be nonnegative')
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.physical_gpu)
    os.environ.setdefault('OMNI_KIT_ACCEPT_EULA','YES')
    os.environ.setdefault('OMP_NUM_THREADS','1')
    os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
    root=Path(__file__).resolve().parents[1]
    output=args.output.resolve()
    candidate=args.candidate.resolve()
    wait_log=args.wait_log.resolve()
    if (output/'status.json').exists():parser.error('Use a fresh output directory')
    output.mkdir(parents=True,exist_ok=True)
    state=dict(supervisor_pid=os.getpid(),physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
               candidate=str(candidate),phase='waiting_for_heading_training',next_stage='validate all six gaits before selector training')
    def update(**kw):
        state.update(kw);state['updated_at']=datetime.datetime.now().astimezone().isoformat()
        temp=output/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(output/'status.json')
        print(json.dumps(state),flush=True)
    def execute(cmd,log,required):
        log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('w') as stream:
            child=subprocess.Popen(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
            update(child_pid=child.pid,active_log=str(log),command=cmd)
            result=child.wait()
        if result or any(not p.is_file() for p in required):raise RuntimeError(f'Failed: {log}, exit={result}')
    common=[sys.executable,'-u','isaaclab_port/run.py','--device','cuda:0','--viz','none','--mode','play',
            '--training-stage','flat-heading','--terrain','flat','--gait-suite','--eval-gaits',
            'limping','hopping','trotting','running','bounding','pronking','--checkpoint',str(candidate),'--vx','1.0']
    try:
        update()
        deadline=time.monotonic()+3600
        while not (candidate.is_file() and wait_log.is_file() and 'go2 PPO baseline checkpoint:' in wait_log.read_text()):
            if time.monotonic()>deadline:raise RuntimeError('Heading-training wait exceeded one hour')
            time.sleep(10)
        update(phase='validating_heading')
        folder=output/'lowlevel/evaluation'
        if args.reuse_evaluation:
            previous=args.reuse_evaluation.resolve()
            previous_state=json.loads((previous.parents[1]/'status.json').read_text())
            if Path(previous_state['candidate'])!=candidate:raise ValueError('Reusable evaluation has a different checkpoint')
            shutil.copytree(previous,folder)
            update(reused_evaluation_from=str(previous))
        else:
            execute(common+['--collision-only','--num-envs','8','--steps','500','--output',str(folder)],
                    output/'lowlevel/evaluation.log',[folder/'summary.json'])
        result=validate(folder)
        if not result['accepted']:
            update(phase='rejected_heading',acceptance=str(folder/'acceptance.json'),child_pid=None)
            return
        shutil.copy2(candidate,output/'lowlevel.pt')
        update(phase='recording_lowlevel',lowlevel_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
               acceptance=str(folder/'acceptance.json'))
        videos=output/'lowlevel/videos'
        metrics=output/'lowlevel/video_metrics'
        execute(common+['--num-envs','1','--steps','400','--video-dir',str(videos),'--output',str(metrics)],
                output/'lowlevel/videos.log',[metrics/'summary.json'])
        import imageio.v2 as imageio
        import imageio_ffmpeg
        validation=[]
        names=[r['gait'] for r in result['results']]
        for name in names:
            reader=imageio.get_reader(videos/f'{name}.mp4');metadata=reader.get_meta_data();count=sum(1 for _ in reader);reader.close()
            if count!=200 or metadata['fps']!=25:raise RuntimeError(f'Invalid low-level video {name}')
            validation.append(dict(gait=name,frames=count,fps=metadata['fps']))
        (output/'lowlevel/video_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-filter_complex_threads','1']
        for name in names:cmd+=['-i',str(videos/f'{name}.mp4')]
        filters=[f'[{i}:v]scale=480:270[v{i}]' for i in range(6)]
        filters+=[''.join(f'[v{i}]' for i in range(6))+'xstack=inputs=6:layout=0_0|480_0|960_0|0_270|480_270|960_270[out]']
        cmd+=['-filter_complex',';'.join(filters),'-map','[out]','-an','-c:v','libx264','-threads','2','-crf','20',
              '-pix_fmt','yuv420p','-movflags','+faststart',str(output/'lowlevel/all_gaits.mp4')]
        subprocess.run(cmd,check=True)
        rows=json.loads((metrics/'summary.json').read_text())
        # A short single-environment recording can expose failures hidden by the
        # separate multi-environment acceptance test. Do not start high-level
        # training if it regresses into falls or persistent heading drift.
        video_result=validate(metrics)
        if not video_result['accepted']:
            update(phase='rejected_recording',acceptance=str(metrics/'acceptance.json'),child_pid=None)
            return
        model_description = (f'平地重新微调 {args.refinement_updates} 次更新，保留原 WTW 适应模块及步态特征，仅训练最后动作层。'
                             if args.refinement_updates else
                             '已比较多组重新微调候选；这些候选未优于原第 400 轮权重，因此保留原第 400 轮策略权重。')
        lines=['# 航向修正后的六步态 Demo','',
               model_description + '控制器加入按步态调度的平滑陀螺仪偏航反馈，并修复手动重置时历史观测缓存未失效的问题；候选比较记录见 ../../go2_heading_refine_20261202/AUDIT.md。',
               '验收为每步态 8 个环境、每环境 10 秒；另录制单环境各 8 秒，保留完整启动与重置。','',
               '[六步态网格背景合集](all_gaits.mp4)','',
               '| 步态 | vx RMSE | yaw RMSE | 最差机器人平均偏航 | 失稳 | 单项视频 |',
               '|---|---:|---:|---:|---:|---|']
        for item in result['results']:
            r=item['metrics'];name=r['gait'];worst=max(abs(v) for v in item['per_env_steady_yaw_mean'])
            lines.append(f'| {name} | {r["steady_vx_rmse"]:.3f} | {r["steady_yaw_rmse"]:.3f} | {worst:.3f} | {r["total_falls"]} | [{name}](videos/{name}.mp4) |')
        lines+=['','速度单位 m/s，偏航角速度单位 rad/s。航向误差有改善并通过短时平地验收，不表示误差为零，也不代表恢复或真机能力已验证。',
                '完整阈值与逐机器人数据见 `evaluation/acceptance.json`；单环境录制还单独执行相同验收，见 `video_metrics/acceptance.json`。']
        (output/'lowlevel/REPORT.md').write_text('\n'.join(lines)+'\n')
        update(phase='training_selector',child_pid=None)
        high=output/'highlevel'
        execute([sys.executable,'-u','isaaclab_port/train_selector_pipeline.py','--lowlevel-checkpoint',str(output/'lowlevel.pt'),
                 '--output',str(high),'--num-envs','128','--iterations','2000','--physical-gpu',str(args.physical_gpu)],
                output/'highlevel_supervisor.log',[high/'REPORT.md'])
        update(phase='complete',child_pid=None,report=str(high/'REPORT.md'))
    except BaseException as error:
        update(phase='failed',reason=str(error),child_pid=None);traceback.print_exc();raise


if __name__=='__main__':main()
