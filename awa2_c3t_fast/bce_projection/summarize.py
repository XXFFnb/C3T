"""Fixed endpoint five-metric comparisons, exact stopping decision, TRAIN audit."""
import argparse
import csv
import json
import math
from pathlib import Path

from ..common import atomic_json, read_json, require, sha
from ..metrics import METRICS
from .protocol import (ARMS, DEFAULT_RUN, EPOCHS, EXPOSURES, MODULES,
                       SOURCE_RUN, UPDATES, experiment_source, objective_spec)


def seal_training(directory, ready, write=False):
    import numpy as np
    receipt = read_json(directory/'TRAINING_COMPLETE.json')
    ident = receipt['identity']
    require(receipt['status'] == 'COMPLETE_FIXED_FINAL_EPOCH' and receipt['epoch'] == EPOCHS
        and receipt['optimizer_updates'] == UPDATES and receipt['exposures'] == EXPOSURES
        and receipt['trainable_parameters'] == 5976819
        and not receipt['VALIDATION_opened'] and not receipt['TEST_opened'], 'fixed TRAIN-only budget failed')
    require(ident['arm'] in ARMS and ident['seed'] == 0
        and ident['objective'] == objective_spec(ident['arm'])
        and ident['experiment_source'] == experiment_source()
        and ident['initial_model_sha256'] == ready['initial_model_sha256']
        and ident['sampling_schedule_sha256'] == ready['schedule_sha256']
        and sha(directory/'schedule.npy') == ready['schedule_sha256'], 'projection method/source/data changed')
    require(sha(directory/'final_epoch20.pt') == receipt['checkpoint_sha256'], 'fixed endpoint changed')
    require(not (directory/'PROJECTION_STOP.json').exists(), 'projection stopping condition occurred')
    trace = [json.loads(line) for line in (directory/'projection_trace.jsonl').read_text().splitlines()]
    require([r['update'] for r in trace] == list(range(1, UPDATES+1)), '9320 projection records required')
    with (directory/'supervision_trace.csv').open(newline='') as stream:
        loss_rows = list(csv.DictReader(stream))
    require([int(r['update']) for r in loss_rows] == list(range(1, UPDATES+1))
        and sum(int(r['images']) for r in loss_rows) == EXPOSURES
        and sum(int(r['L_images']) for r in loss_rows) == 9751
        and all(int(r['potential_valid_triples']) > 0 and int(r['L_images']) > 0 for r in loss_rows),
        'supervision trace or image exposures changed')
    schedule = np.load(directory/'schedule.npy', allow_pickle=False)
    exposures = np.load(directory/'exposure.npy', allow_pickle=False)
    require(np.array_equal(exposures, np.bincount(schedule.ravel(), minlength=29773)), 'exposure accounting differs')
    low = {m: sum(r['modules'][m]['low_retention'] for r in trace) for m in MODULES}
    require(all(v <= UPDATES/2 for v in low.values()), 'retention stopping condition was ignored')
    audits = [r for r in trace if r['adam'] is not None]
    require({r['update'] for r in audits} == {1} | {u for u in range(1, UPDATES+1)
        if u % 100 == 0 or u % 466 == 0}, 'Adam audit schedule changed')
    value = dict(status='COMPLETE_BCE_PROJECTION_FIXED_FT0',
        training_receipt_sha256=sha(directory/'TRAINING_COMPLETE.json'),
        projection_trace_sha256=sha(directory/'projection_trace.jsonl'),
        supervision_trace_sha256=sha(directory/'supervision_trace.csv'),
        diagnostics_sha256=sha(directory/'diagnostics.csv'), low_retention_updates=low,
        updates=UPDATES, exposures=EXPOSURES, TRAIN_L_exposures=9751,
        Adam_receipt_checked_every_update=True, Adam_direction_audits=len(audits),
        VAL_opened=False, TEST_opened=False)
    path = directory/'PROJECTION_COMPLETE.json'
    if path.exists():
        require(read_json(path) == value, 'sealed projection trace changed')
    else:
        require(write, 'projection completion seal missing')
        atomic_json(path, value)
    return value


def decision(rows):
    p, n, c = rows['P'], rows['N'], rows['S-C']
    task, concept = 'Overall Accuracy', 'Concept Accuracy'
    checks = dict(P_task_above_S_C=p[task] > c[task], P_concept_at_least_S_C=p[concept] >= c[concept],
        P_other_three_at_least_S_C=all(p[k] >= c[k] for k in METRICS if k not in (task, concept)),
        P_task_and_concept_at_least_N=p[task] >= n[task] and p[concept] >= n[concept],
        P_at_least_one_task_concept_above_N=p[task] > n[task] or p[concept] > n[concept])
    return dict(checks=checks, numerical_gate_passed=all(checks.values()),
        next_action='USER_DECIDES_INDEPENDENT_SEEDS' if all(checks.values()) else 'STOP_NO_TUNING',
        independent_validation=False, FT0_is_development_seed=True)


def phase_rows(out):
    def avg(values):
        values = [v for v in values if v is not None]
        return sum(values)/len(values) if values else None
    rows = []
    for arm in ARMS:
        directory = out/'finetune_seed0'/arm
        trace = [json.loads(line) for line in (directory/'projection_trace.jsonl').read_text().splitlines()]
        with (directory/'supervision_trace.csv').open(newline='') as stream:
            losses = list(csv.DictReader(stream))
        for epoch in range(1, 21):
            batch = trace[(epoch-1)*466:epoch*466]
            logs = losses[(epoch-1)*466:epoch*466]
            for module in MODULES:
                r = dict(arm=arm, epoch=epoch, module=module, updates=len(batch),
                    TRAIN_L_exposures=sum(int(t['L_images']) for t in logs),
                    CE=avg(float(t['CE']) for t in logs), KL=avg(float(t['KL']) for t in logs),
                    BCE_L=avg(float(t['BCE_L']) for t in logs), C3T=avg(float(t['raw_C3T']) for t in logs))
                for key in ('BCE_norm', 'raw_norm', 'projected_norm', 'control_norm',
                    'raw_BCE_cosine', 'projected_BCE_cosine', 'control_BCE_cosine', 'retained_ratio'):
                    r[key] = avg(v['modules'][module][key] for v in batch)
                r['projection_trigger_rate'] = avg(v['modules'][module]['triggered'] for v in batch)
                r['low_retention_rate'] = avg(v['modules'][module]['low_retention'] for v in batch)
                audits = [v for v in batch if v['adam'] is not None]
                r['Adam_audits'] = len(audits)
                for alternative in ('raw', 'P', 'N'):
                    r['Adam_'+alternative+'_incremental_BCE_cosine'] = avg(
                        v['adam'][alternative][module]['incremental_BCE_cosine'] for v in audits)
                    r['Adam_'+alternative+'_negative_fraction'] = avg(
                        v['adam'][alternative][module]['incremental_BCE_dot'] < 0 for v in audits)
                rows.append(r)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--baseline-run', type=Path, default=SOURCE_RUN)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    from ..improvements_e3.summarize import checked_evaluation
    new = checked_evaluation(out, 'COMPLETE_BCE_PROJECTION_FT0_FIXED_VAL')
    old = checked_evaluation(args.baseline_run, 'COMPLETE_PAIRED_RESAMPLING_FT0_FIXED_VAL')
    for run in (out, args.baseline_run):
        complete = read_json(run/'evaluation/COMPLETE.json')
        require(sha(run/'evaluation/IDENTITY.json') == complete['seal_sha256'],
                'evaluation model seal changed: '+str(run))
        for name, expected in complete['prediction_sha256'].items():
            require(sha(run/'evaluation'/name) == expected, 'sealed predictions changed: '+name)
    require({r['arm'] for r in new['per_seed']} == set(ARMS) and
        all(r['seed'] == 0 for r in new['per_seed']+old['per_seed']), 'only paired FT0 is authorized')
    ready = read_json(out/'PREPARED.json')
    old_seal = read_json(args.baseline_run/'evaluation/IDENTITY.json')
    require(sha(args.baseline_run/'evaluation/IDENTITY.json') ==
        read_json(args.baseline_run/'evaluation/COMPLETE.json')['seal_sha256'], 'old evaluation seal changed')
    for entry in old_seal['models']:
        ident = entry['receipt']['identity']
        require(ident['StageA100_sha256'] == ready['StageA100_sha256'] and
            ident['initial_model_sha256'] == ready['initial_model_sha256'] and
            ident['sampling_schedule_sha256'] == ready['schedule_sha256'], 'old controls are not matched')
    rows = {r['arm']: r for r in old['per_seed']+new['per_seed']}
    require(set(rows) == {'S-C', 'S-E3', 'P', 'N'} and
        all(math.isfinite(float(r[k])) for r in rows.values() for k in METRICS), 'invalid five-metric results')
    for arm in ARMS:
        seal_training(out/'finetune_seed0'/arm, ready)
    deltas = [dict(comparison=a+' - '+b, **{k: rows[a][k]-rows[b][k] for k in METRICS})
        for a, b in (('P', 'N'), ('P', 'S-C'), ('P', 'S-E3'), ('N', 'S-C'), ('N', 'S-E3'))]
    gate = decision(rows)
    phases = phase_rows(out)
    from ..evaluate import write_csv
    write_csv(out/'metrics_FT0.csv', [dict(method=arm, seed=0, **{k: rows[arm][k] for k in METRICS})
        for arm in ('S-C', 'S-E3', 'P', 'N')])
    write_csv(out/'paired_deltas_FT0.csv', deltas)
    write_csv(out/'projection_diagnostics_by_epoch.csv', phases)
    lines = ['# AwA2 BCE-Protected C3T FT0 Results', '',
        'FT0为开发种子；固定epoch20，20epochs/9320updates。没有最佳epoch筛选、重新训练旧组或TEST。', '',
        '| 方法 | '+' | '.join(METRICS)+' |', '|---|'+'---:|'*5]
    for arm in ('S-C', 'S-E3', 'P', 'N'):
        lines.append('| '+arm+' | '+' | '.join(f'{rows[arm][k]:.4f}' for k in METRICS)+' |')
    lines.extend(['', '| 配对差值 (pp) | '+' | '.join(METRICS)+' |', '|---|'+'---:|'*5])
    for row in deltas:
        lines.append('| '+row['comparison']+' | '+' | '.join(f'{row[k]:+.4f}' for k in METRICS)+' |')
    lines.extend(['', '预设数值门槛：'+('全部通过；仅供用户决定是否验证独立种子。' if gate['numerical_gate_passed']
        else '未通过，停止，不调整权重、epoch、阈值或筛选样本。'), '',
        '所有负向差值均保留；P−N才是方向干预的主要对照。N在自身状态计算范数比例；同状态/同batch严格匹配，分叉后实际累计剂量不保证相等。', '',
        '欧氏投影并非Adam保护保证。`projection_diagnostics_by_epoch.csv`同时报告raw/P/N的Adam增量方向；若实际Adam冲突没有减少，不将数值改善解释为保护机制获证。', '',
        'Concept Accuracy为3700×85个二元槽正确比例；Concept Macro-F1按85概念宏平均。阈值固定0.5，参考为TRAIN-L150类级代理。', '',
        '新原始指标：`evaluation/RESULTS.json`；旧原始指标：`'+str(args.baseline_run/'evaluation/RESULTS.json')+'`。'])
    (out/'AWA2_BCE_PROJECTION_RESULTS.md').write_text('\n'.join(lines)+'\n')
    atomic_json(out/'SUMMARY.json', dict(per_seed=rows, paired_deltas=deltas, decision=gate,
        TEST_opened=False, fixed_epoch=20, old_results_modified=False))
    print(out/'AWA2_BCE_PROJECTION_RESULTS.md', gate, flush=True)


if __name__ == '__main__':
    main()
