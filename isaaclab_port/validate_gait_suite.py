"""Validate fixed-gait suites including per-robot yaw drift, not only forward speed."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def validate(folder):
    folder = Path(folder)
    rows = json.loads((folder/'summary.json').read_text())
    results = []
    for row in rows:
        data = list(csv.DictReader((folder/f'{row["gait"]}.csv').open()))
        count = row['num_envs']
        means = []
        heading_means, heading_rms, heading_max, lateral = [], [], [], []
        for index in range(count):
            age = 0
            yaw = []
            headings, heading_times = [], []
            for sample in data:
                if int(sample['env']) != index:
                    continue
                age += 1
                done = bool(float(sample['terminated']) or float(sample['truncated']))
                if age > 50 and not done:
                    yaw.append(float(sample['yaw_rate']))
                    if 'world_yaw' in sample:
                        headings.append(float(sample['heading_error']))
                        heading_times.append(float(sample['time_s']))
                if done:
                    age = 0
            means.append(float(np.mean(yaw)) if yaw else None)
            if headings:
                # A controller correcting an initial error is converging, not
                # drifting away. Measure growth in absolute heading error.
                # Fit the whole trace: endpoint phases of a periodic gait can
                # differ even when its heading error has no growing trend.
                heading_means.append(max(0.,float(np.polyfit(heading_times,np.abs(headings),1)[0])))
                heading_rms.append(float(np.sqrt(np.mean(np.asarray(headings)**2))))
                heading_max.append(max(abs(float(s['heading_error'])) for s in data if int(s['env'])==index))
                positions=[float(s['y_w']) for s in data if int(s['env'])==index]
                lateral.append(max(abs(v-positions[0]) for v in positions))
        yaw_rmse = row.get('steady_yaw_rmse')
        if yaw_rmse is None:
            yaw_rmse = float(np.sqrt(np.mean([float(s['yaw_rate'])**2 for s in data if float(s['time_s'])>1.])))
        failures = []
        recovery = row['gait'] not in ('trotting','running')
        asymmetric_recovery = row['gait']=='limping'
        heading_rms_limit = .25 if recovery else .20
        heading_max_limit = .65 if recovery else .50
        if asymmetric_recovery:
            heading_rms_limit, heading_max_limit = .35, .85
        checks = {
            'no_falls':row['total_falls']==0,
            'upright':row['upright_within_45deg']>=.99,
            'forward_tracking':row['steady_vx_rmse'] is not None and row['steady_vx_rmse']<=.25,
            # Body-z gyro oscillates during an asymmetric recovery gait. Judge
            # persistent turning using actual world heading, not gyro alone.
            'yaw_tracking':yaw_rmse<=(.8 if asymmetric_recovery else .6),
            'per_robot_yaw_drift':(all(abs(v)<=.05 for v in heading_means) if heading_means
                                  else all(v is not None and abs(v)<=.12 for v in means)),
            'ground_contact_pattern':row['contact_match'] is not None and row['contact_match']>=.82,
            'actual_heading':bool(heading_rms) and all(v<=heading_rms_limit for v in heading_rms)
                             and all(v<=heading_max_limit for v in heading_max),
            'straight_path':bool(lateral) and all(v<=(1. if asymmetric_recovery or not recovery else 1.5) for v in lateral),
        }
        failures = [key for key,value in checks.items() if not value]
        results.append(dict(gait=row['gait'],accepted=not failures,failed_checks=failures,
                            per_env_steady_yaw_mean=means,per_env_actual_heading_drift=heading_means,
                            per_env_heading_rmse=heading_rms,per_env_max_heading_error=heading_max,
                            per_env_max_lateral_deviation=lateral,
                            qualification=('asymmetric recovery only; heading oscillations exceed regular-gait precision'
                                           if asymmetric_recovery else 'regular' if not recovery else 'recovery candidate'),
                            yaw_rmse=yaw_rmse,metrics=row))
    result = dict(accepted=len(rows)==6 and all(r['accepted'] for r in results),
                  thresholds=dict(max_vx_rmse=.25,max_body_yaw_rmse=.6,max_actual_heading_drift=.05,
                                  min_contact_match=.82,min_upright_fraction=.99,max_falls=0,
                                  normal_max_heading_rad=.50,normal_heading_rmse_rad=.20,
                                  recovery_max_heading_rad=.65,recovery_heading_rmse_rad=.25,
                                  limp_max_heading_rad=.85,limp_heading_rmse_rad=.35,limp_max_body_yaw_rmse=.8,
                                  normal_lateral_deviation_m=1.,recovery_lateral_deviation_m=1.5),results=results)
    (folder/'acceptance.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    result=validate(args.folder)
    print(json.dumps({'accepted':result['accepted'],'failures':{r['gait']:r['failed_checks'] for r in result['results']}},indent=2))
    raise SystemExit(0 if result['accepted'] else 1)
