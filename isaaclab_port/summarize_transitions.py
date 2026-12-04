"""Aggregate a completed matched-entry comparison and export research plots."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from compare_transitions import GAITS, METHODS, read_trace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    args=parser.parse_args();root=args.input.resolve()
    status=json.loads((root/'status.json').read_text())
    if status['phase']!='complete':raise RuntimeError('Comparison is not complete')
    results=json.loads((root/'results.json').read_text())
    cases={(r['method'],r['speed']):json.loads((root/f"{r['method']}_v{r['speed']:.1f}"/'analysis.json').read_text()) for r in results}
    speeds=sorted({r['speed'] for r in results})
    first_keys={}
    for method in METHODS:
        first_keys[method]={(speed,e['env']) for speed in speeds for e in cases[method,speed]['events']
            if abs(e['time_s']-e['dwell_s'])<1e-6 and e['eligible']}
    common=set.intersection(*first_keys.values())
    totals={};failures=[]
    for method in METHODS:
        subset=[cases[method,s] for s in speeds]
        windows=[];matrix=np.zeros((6,6),dtype=int);critical=[]
        for speed in speeds:
            case=cases[method,speed]
            data=read_trace(root/f'{method}_v{speed:.1f}'/'replay.steps.csv')
            for event in case['events']:
                if abs(event['time_s']-event['dwell_s'])>1e-6 or (speed,event['env']) not in common:continue
                w=data[(data['env']==event['env']) & (data['time_s']>event['time_s']+1e-6) & (data['time_s']<=event['time_s']+1+1e-6)]
                done=np.flatnonzero((w['terminated']+w['timeout'])>.5)
                if len(done):w=w[:done[0]+1]
                windows.append(w)
            for p in case['per_protocol']:
                matrix[p['source'],p['target']]+=p['falls']>0
                if p['falls']:
                    failures.append(dict(method=method,speed=speed,**p))
                if p['source']==1 and p['target']==3:
                    critical.append(dict(speed=speed,**p))
        w=np.concatenate(windows)
        totals[method]=dict(protocols=sum(r['protocols'] for r in subset),
            fall_free_protocols=sum(r['fall_free_protocols'] for r in subset),
            falls=sum(r['total_falls'] for r in subset),timeouts=sum(r['total_timeouts'] for r in subset),
            scheduled_hot_switches=sum(r['scheduled_hot_switches'] for r in subset),
            eligible_hot_switches=sum(r['eligible_hot_switches'] for r in subset),
            eligible_failed_switches=sum(r['eligible_failed_switches'] for r in subset),
            common_first_switches=len(common),common_first_samples=len(w),
            roll_rmse_deg=float(np.sqrt(np.mean(w['roll']**2))*180/math.pi),
            pitch_rmse_deg=float(np.sqrt(np.mean(w['pitch']**2))*180/math.pi),
            vx_rmse=float(np.sqrt(np.mean((w['vx']-w['vx_cmd'])**2))),
            torque_peak_nm=float(w['torque_peak'].max()),
            contact_error=float(w['contact_error'].mean()),
            mean_saturation=float(w['saturation'].mean()),
            command_normalized_cot=float(w['cot'].mean()),
            failed_protocols_by_pair=matrix.tolist(),run_pronk=critical)
    aggregate=dict(methods=totals,speeds=speeds,common_first_switches=len(common),
        summarizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope='Frozen actor; 270 full protocols and 540 scheduled hot switches per method. Primary outcome is full-protocol falls. Common first-switch attitude windows are truncated at reset.')
    (root/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    with (root/'failed_protocols.csv').open('w',newline='') as stream:
        if failures:
            writer=csv.DictWriter(stream,fieldnames=list(failures[0]));writer.writeheader();writer.writerows(failures)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#767676','#277da8','#30966f'];labels=['Fixed 0.5 s','BGS / WTW','TFGait / WTW']
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    x=np.arange(len(speeds));width=.24
    for i,method in enumerate(METHODS):
        axes[0].bar(x+(i-1)*width,[90-cases[method,s]['fall_free_protocols'] for s in speeds],width,color=colors[i],label=labels[i])
    axes[0].set(xticks=x,xticklabels=speeds,xlabel='Command speed (m/s)',ylabel='Failed protocols / 90',title='Full-protocol failures')
    axes[0].legend(frameon=False,fontsize=8)
    x=np.arange(2)
    for i,method in enumerate(METHODS):
        axes[1].bar(x+(i-1)*width,[totals[method]['roll_rmse_deg'],totals[method]['pitch_rmse_deg']],width,color=colors[i],label=labels[i])
    axes[1].set(xticks=x,xticklabels=['Roll','Pitch'],ylabel='RMSE (degrees)',title=f'First hot switch: {len(common)} matched entries')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.savefig(root/'comparison.png',dpi=180);fig.savefig(root/'comparison.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
    names=['Trot','Run','Bound','Pronk','Limp','Hop'];vmax=max(max(np.asarray(totals[m]['failed_protocols_by_pair']).max() for m in METHODS),1)
    for i,method in enumerate(METHODS):
        a=np.asarray(totals[method]['failed_protocols_by_pair'],dtype=float);np.fill_diagonal(a,np.nan)
        im=axes[i].imshow(a,cmap='YlOrRd',vmin=0,vmax=vmax)
        axes[i].set(xticks=range(6),xticklabels=names,yticks=range(6),yticklabels=names,title=labels[i],xlabel='Target',ylabel='Source')
        axes[i].tick_params(axis='x',labelrotation=45)
        for r in range(6):
            for c in range(6):
                if r!=c:axes[i].text(c,r,str(int(a[r,c])),ha='center',va='center',color='black')
    fig.colorbar(im,ax=axes,label='Failed protocols / 9 per ordered pair',shrink=.85)
    fig.savefig(root/'pair_failures.png',dpi=180);fig.savefig(root/'pair_failures.pdf');plt.close(fig)
    report=(root/'REPORT.md').read_text()
    conclusion=['\n## 汇总与共同进入状态比较\n',
        '| 方法 | 全程无跌倒环境 | 跌倒次数 | 共同首次切换滚转 RMSE ° | 共同首次切换俯仰 RMSE ° |\n',
        '|---|---|---|---|---|\n']
    for m in METHODS:
        t=totals[m];conclusion.append(f"| {m} | {t['fall_free_protocols']}/{t['protocols']} | {t['falls']} | {t['roll_rmse_deg']:.2f} | {t['pitch_rmse_deg']:.2f} |\n")
    conclusion += [f'\n姿态数值另取三种方法都满足进入条件的 {len(common)} 个首次热切换，避免各自可用样本不同导致比较偏差。各方法实际窗口采样数见 aggregate.json，发生跌倒的窗口仍在终止处截断，因此跌倒数优先于姿态 RMSE 解读。\n',
        '\n![三种调度器比较](comparison.png)\n\n![各有向步态对的失败分布](pair_failures.png)\n',
        '\n失败协议明细见 [failed_protocols.csv](failed_protocols.csv)，完整汇总及 Run→Pronk 各速度/进入相位结果见 [aggregate.json](aggregate.json)。两张图均同时保存 PDF，便于导出。\n']
    conclusion += ['\n### Run → Pronk → Run 专项\n',
        '| 方法 | 全程无跌倒协议 | 跌倒次数 |\n','|---|---|---|\n']
    for m in METHODS:
        trials=totals[m]['run_pronk']
        conclusion.append(f"| {m} | {sum(t['falls']==0 for t in trials)}/{len(trials)} | {sum(t['falls'] for t in trials)} |\n")
    conclusion += ['\n本轮 BGS 总跌倒次数略低于 fixed，但其滚转、速度和接触误差并未同步改善；TFGait 在 Run→Pronk→Run 的九组协议中未跌倒，但其他步态对出现退化，总体跌倒更多。两种方法都未满足零跌倒验收，当前默认方法仍保留 fixed，也未启动新高层训练。上述结果不足以证明哪篇论文的方法更优，亦未测试微调后的策略或困难混合地形。后续若比较训练效果，应从同一检查点按相同预算分别训练，再用未参与本轮选择的进入时刻和速度复验。\n']
    marker='\n## 汇总与共同进入状态比较\n'
    report=report.split(marker)[0]
    (root/'REPORT.md').write_text(report+''.join(conclusion))
    print(json.dumps({m:{k:v for k,v in t.items() if k not in ('failed_protocols_by_pair','run_pronk')} for m,t in totals.items()},indent=2))


if __name__=='__main__':main()
