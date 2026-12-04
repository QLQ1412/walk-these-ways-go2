"""Compare fixed, released-BGS and TFGait schedulers over one frozen WTW actor.

Run with the isaaclab Python. Each simulator child is isolated and sequential,
uses only the requested physical GPU, and saves its command and 50 Hz evidence.
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

import numpy as np

METHODS = ("fixed", "bgs", "tfgait")
GAITS = ("trotting", "running", "bounding", "pronking", "limping", "hopping")


def read_trace(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    if not all(np.isfinite(data[name]).all() for name in data.dtype.names):
        raise RuntimeError(f"Non-finite telemetry: {path}")
    return data


def analyse(path, dwell_times):
    data = read_trace(path)
    summary = json.loads(path.with_name("replay.summary.json").read_text())
    protocols, events, windows = [], [], []
    for i in range(summary["num_envs"]):
        a = data[data["env"] == i]
        source = (i//5)%6
        target = i%5 + (i%5 >= source)
        dwell = dwell_times[(i//30)%len(dwell_times)]
        protocols.append(dict(env=i,source=source,target=target,dwell_s=dwell,
            falls=int(a["terminated"].sum()),timeouts=int(a["timeout"].sum()),
            min_height=float(a["base_z"].min())))
        for t, before, after in ((dwell,source,target),(2*dwell,target,source)):
            prior = a[a["time_s"] <= t+1e-6][-1]
            end = t+dwell if t == dwell else summary["seconds_per_env"]
            horizon = a[(a["time_s"] > t+1e-6) & (a["time_s"] <= end+1e-6)]
            window = horizon[horizon["time_s"] <= t+1.+1e-6]
            eligible = bool(prior["age_s"] >= 2.5 and prior["target"] == before and prior["progress"] >= .9999)
            accepted = horizon[(horizon["accepted"] > .5) & (horizon["time_s"] <= t+.021)]
            # Stop the RMSE window at the first terminal/reset sample. A reset
            # must not make the unstable final posture disappear from the data.
            terminals=np.flatnonzero((window["terminated"]+window["timeout"])>.5)
            if len(terminals):
                window=window[:terminals[0]+1]
            record=dict(env=i,source=before,target=after,time_s=t,dwell_s=dwell,eligible=eligible,
                accepted=bool(len(accepted) and accepted[0]["target"] == after),
                duration_s=float(accepted[0]["duration_s"]) if len(accepted) else None,
                horizon_falls=int(horizon["terminated"].sum()),
                min_height=float(horizon["base_z"].min()),samples_1s=len(window),
                roll_rmse_deg=float(np.sqrt(np.mean(window["roll"]**2))*180/math.pi),
                pitch_rmse_deg=float(np.sqrt(np.mean(window["pitch"]**2))*180/math.pi))
            events.append(record)
            if eligible:
                windows.append(window)
    w = np.concatenate(windows) if windows else data[:0]
    scalar = lambda key,fn: float(fn(w[key])) if len(w) else None
    result=dict(method=summary["transition_method"],protocols=len(protocols),
        fall_free_protocols=sum(p["falls"] == 0 for p in protocols),
        total_falls=summary["total_falls"],total_timeouts=summary["total_timeouts"],
        scheduled_hot_switches=len(events),eligible_hot_switches=sum(e["eligible"] for e in events),
        accepted_hot_switches=sum(e["accepted"] for e in events),
        eligible_failed_switches=sum(e["horizon_falls"]>0 for e in events if e["eligible"]),
        startup_min_height=float(data["base_z"][data["time_s"]<=1.2+1e-6].min()),
        min_height=float(data["base_z"].min()),steady_vx_rmse=summary["steady_vx_rmse"],
        roll_rmse_deg=scalar("roll",lambda x:np.sqrt(np.mean(x*x))*180/math.pi),
        pitch_rmse_deg=scalar("pitch",lambda x:np.sqrt(np.mean(x*x))*180/math.pi),
        transition_vx_rmse=float(np.sqrt(np.mean((w["vx"]-w["vx_cmd"])**2))) if len(w) else None,
        contact_error=scalar("contact_error",np.mean),cot_command_normalized=scalar("cot",np.mean),
        saturation=scalar("saturation",np.mean),torque_peak_nm=scalar("torque_peak",np.max),
        mean_duration_s=float(np.mean([e["duration_s"] for e in events if e["eligible"] and e["duration_s"] is not None])),
        note="Attitude/effort metrics use first 1 s after eligible scheduled hot switches, truncated at reset; falls cover the full protocol.",
        events=events,per_protocol=protocols)
    return result


def verify_entry_prefix(path, baseline_path, dwell_times):
    data=read_trace(path);baseline=read_trace(baseline_path)
    dwell=np.asarray(dwell_times)[(data['env'].astype(int)//30)%len(dwell_times)]
    bdwell=np.asarray(dwell_times)[(baseline['env'].astype(int)//30)%len(dwell_times)]
    a=data[data['time_s']<=dwell+1e-6];b=baseline[baseline['time_s']<=bdwell+1e-6]
    if len(a)!=len(b) or not np.array_equal(a[['time_s','env']],b[['time_s','env']]):
        raise RuntimeError('Unmatched warm-up rows')
    fields=['roll','pitch','base_z','vx','vy','yaw_rate','phase_fl','phase_fr','phase_rl','phase_rr']
    diffs={k:float(np.max(np.abs(a[k]-b[k]))) for k in fields}
    if max(diffs.values())>1e-5:
        raise RuntimeError(f'First-switch entry states differ: {diffs}')
    return dict(max_abs_difference=diffs,rows=len(a),tolerance=1e-5)


def report(output, results):
    public = [{k:v for k,v in r.items() if k not in ("events","per_protocol","entry_verification")} for r in results]
    (output/"results.json").write_text(json.dumps(public,indent=2)+"\n")
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(public[0]));writer.writeheader();writer.writerows(public)
    text=["# WTW 步态切换调度器对照\n",
        "使用同一冻结底层、同一启动流程、相同目标序列。fixed 为原 0.5 秒 smoothstep；BGS 为原仓库 BIOSYNCSTATIC 的 WTW 兼容移植；TFGait 为论文式（4）–（6）。\n",
        "前 2.6 秒统一使用 fixed 调度器，随后启用被测方法。每次比较都校验第一次热切换前的全部姿态、速度和四足参考相位，与 fixed 对照最大差值不超过 1e-5；校验失败即停止，避免不同起步状态影响比较。\n",
        "每个速度 90 个环境：30 对有向步态 × 3 个首次切换时间（3.6/4.0/4.4 s）。每环境两次有计划的热切换，运行 13.2 s。种子固定 43；切换时间变化用于改变进入相位，不能解释为三个独立随机种子。\n",
        "| 速度 m/s | 方法 | 全程无跌倒环境 | 跌倒次数 | 合格进入状态的切换数 | 滚转 RMSE ° | 俯仰 RMSE ° | 切换速度 RMSE m/s | 平均过渡 s |\n",
        "|---|---|---|---|---|---|---|---|---|\n"]
    for r in public:
        text.append(f"| {r['speed']} | {r['method']} | {r['fall_free_protocols']}/{r['protocols']} | {r['total_falls']} | {r['eligible_hot_switches']}/{r['scheduled_hot_switches']} | {r['roll_rmse_deg']:.2f} | {r['pitch_rmse_deg']:.2f} | {r['transition_vx_rmse']:.3f} | {r['mean_duration_s']:.3f} |\n")
    text += ["\n跌倒统计包含起步、进入源步态、热切换和随后的保持过程。姿态及力矩等统计只使用进入时源步态正确、过渡完成且已运行至少 2.5 秒的热切换，窗口为命令后 1 秒，发生重置时截断并保留终止帧。进入条件不合格的数量单独公开，避免把重置后的 Trot 当成成功切换。\n",
        "\n这比较的是三种调度器与当前 WTW 底层的组合，不是两篇论文完整框架的排名。BGS 未移植足端 Cartesian 参考；TFGait 未替换为 MPC/WBC，也未加入视觉地形分类。两种新调度器均未微调底层，结果不能用于宣称论文方法优劣。\n",
        "\nBGS 依据原 C++，使用命令平移速度、名义机身高度、支撑时长稳定性、离散帧数和增量；TFGait 使用切换开始时的机身平面速度、0.426 m 最大腿长及显式设定的 2.5 m/s 归一化速度上限（不是已验证策略速度上限）。BGS 插值 FL 参考系的四腿相位超前，TFGait 插值该参考系的四腿相位延迟，再映射为策略的四足时钟；不会直接把 WTW 三个组合参数当作论文四腿相位。两者过渡中均锁定目标，完成后再接收新目标。\n",
        "\n原始命令、检查点哈希、源码快照、逐决策 CSV 和 50 Hz `.steps.csv` 均保留。详细结果见 [results.json](results.json)。\n"]
    (output/"REPORT.md").write_text("".join(text))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--physical-gpu",type=int,default=1)
    parser.add_argument("--speeds",type=float,nargs="+",default=[.5,1.,1.2])
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1];output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    checkpoint=args.checkpoint.resolve()
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(args.physical_gpu),OMNI_KIT_ACCEPT_EULA="YES",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    env.pop("DISPLAY",None);env.pop("WAYLAND_DISPLAY",None)
    source=root/"isaaclab_port"
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob("*.py")}
    shutil.copytree(source,output/"source",dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
    manifest=dict(checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        source_sha256=hashes,physical_gpu=args.physical_gpu,speeds=args.speeds,dwell_times=[3.6,4.,4.4],seed=43,warmup_s=2.6)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    state=dict(pid=os.getpid(),phase="running",completed=0,total=len(args.speeds)*3,physical_gpu=args.physical_gpu)
    def update(**kw):
        state.update(kw,updated_at=datetime.datetime.now().astimezone().isoformat())
        p=output/"status.tmp";p.write_text(json.dumps(state,indent=2)+"\n");p.replace(output/"status.json")
        print(json.dumps(state),flush=True)
    results=[]
    try:
        for speed in args.speeds:
            for method in METHODS:
                for name,digest in hashes.items():
                    if hashlib.sha256((source/name).read_bytes()).hexdigest()!=digest:
                        raise RuntimeError(f"Source changed during comparison: {name}")
                folder=output/f"{method}_v{speed:.1f}";folder.mkdir(exist_ok=True)
                command=[sys.executable,"-u","isaaclab_port/run.py","--device","cuda:0","--viz","none",
                    "--collision-only","--startup-mode","blend","--terrain","flat","--mode","adapt-play",
                    "--lowlevel-checkpoint",str(checkpoint),"--selector-baseline","pairs","--gait","trotting",
                    "--transition-method",method,"--transition-seconds",".5","--transition-trace",
                    "--selector-reward","balanced","--num-envs","90","--steps","66","--vx",str(speed),
                    "--seed","43","--pair-dwell-times","3.6","4.0","4.4","--pair-max-switches","2",
                    "--transition-warmup-seconds","2.6",
                    "--output",str(folder/"replay.csv")]
                (folder/"command.json").write_text(json.dumps(command,indent=2)+"\n")
                with (folder/"run.log").open("w") as stream:
                    child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
                    update(method=method,speed=speed,child_pid=child.pid,log=str(folder/"run.log"))
                    code=child.wait()
                if code:raise RuntimeError(f"Simulator exited {code}: {folder/'run.log'}")
                result=analyse(folder/"replay.steps.csv",[3.6,4.,4.4]);result["speed"]=speed
                if method!='fixed':
                    result['entry_verification']=verify_entry_prefix(folder/'replay.steps.csv',output/f'fixed_v{speed:.1f}'/'replay.steps.csv',[3.6,4.,4.4])
                (folder/"analysis.json").write_text(json.dumps(result,indent=2)+"\n")
                results.append(result);report(output,results)
                update(completed=len(results),child_pid=None,last_falls=result["total_falls"])
        update(phase="complete",report=str(output/"REPORT.md"))
    except BaseException as exc:
        update(phase="failed",reason=str(exc),child_pid=None)
        traceback.print_exc();raise


if __name__=="__main__":main()
