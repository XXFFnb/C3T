"""All five FT0 metrics, paired C3T increment, sampling deltas and TRAIN traces."""
import argparse
import csv
import json
import math
from pathlib import Path

from ..common import atomic_json, read_json, require, sha
from ..metrics import METRICS
from .protocol import (ARMS, BASELINE, DEFAULT_RUN, E3_RUN, EPOCHS, EXPOSURES,
                       UPDATES, experiment_source)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def training_statistics(directory, legal, schedule):
    import numpy as np
    receipt = read_json(directory/'TRAINING_COMPLETE.json')
    arm = receipt['identity']['arm']
    rows = read_csv(directory/'supervision_trace.csv')
    require([int(r['update']) for r in rows] == list(range(1, UPDATES+1)),
            'exactly 9320 committed per-update trace rows are required')
    for r in rows:
        require(all(math.isfinite(float(v)) for v in r.values()), 'nonfinite TRAIN trace')
    exposures = np.load(directory/'exposure.npy', allow_pickle=False)
    expected = np.bincount(schedule.ravel(), minlength=len(legal))
    require(np.array_equal(exposures, expected), 'actual image exposures differ from the common schedule')
    expected_l = int(exposures[legal].sum())
    require(sum(int(r['images']) for r in rows) == EXPOSURES
            and sum(int(r['L_images']) for r in rows) == expected_l,
            'trace exposure counts disagree with committed sampler')
    require(all(int(r['L_images']) >= 1 and int(r['potential_valid_triples']) > 0 for r in rows),
            'fixed resampling coverage was not maintained')
    applied = sum(int(r['C3T_applied']) for r in rows)
    require(applied == (UPDATES if arm == 'S-E3' else 0)
            and receipt['valid_triples'] == sum(int(r['applied_valid_triples']) for r in rows),
            'potential/applied C3T supervision was confused')
    audits = {}
    for row in read_csv(directory/'diagnostics.csv'):
        update = int(row['updates'])
        require(1 <= update <= UPDATES, 'uncommitted diagnostic row remains')
        # The shared engine can append a replay after resume. Last committed
        # occurrence is authoritative; one row per update is used in summaries.
        audits[update] = json.loads(row['extra'])
    required = {u for u in range(1, UPDATES+1) if u % 100 == 0 or u % 466 == 0}
    require(set(audits) == required, 'fixed gradient-audit schedule is incomplete')
    stages = []
    for epoch in range(1, EPOCHS+1):
        values = [r for r in rows if int(r['epoch']) == epoch]
        require(len(values) == 466, 'epoch update count changed')
        lc, uc = (sum(int(r[key]) for r in values) for key in ('L_images', 'U_images'))
        probes = [v['component_gradient_audit'] for u, v in audits.items()
                  if (u-1)//466+1 == epoch]
        require(probes and all(p is not None for p in probes), 'gradient audit missing')
        mean = lambda data: sum(data)/len(data) if data else None
        grad = [p['weighted_component_norms'] for p in probes]
        cs = [p['applied_C3T_vs_BCE_cosine'] for p in probes
              if p['applied_C3T_vs_BCE_cosine'] is not None]
        potential_cs = [p['potential_C3T_0025_vs_BCE_cosine'] for p in probes
                        if p['potential_C3T_0025_vs_BCE_cosine'] is not None]
        stages.append(dict(arm=arm, epoch=epoch, updates=466, L_exposures=lc, U_exposures=uc,
            potential_C3T_active_fraction=sum(int(r['potential_active']) for r in values)/466,
            applied_C3T_active_fraction=sum(int(r['C3T_applied']) for r in values)/466,
            potential_valid_triples=sum(int(r['potential_valid_triples']) for r in values),
            applied_valid_triples=sum(int(r['applied_valid_triples']) for r in values),
            L_CE=sum(float(r['L_CE_sum']) for r in values)/lc,
            U_CE=sum(float(r['U_CE_sum']) for r in values)/uc,
            L_KL=sum(float(r['L_KL_sum']) for r in values)/lc,
            U_KL=sum(float(r['U_KL_sum']) for r in values)/uc,
            L_BCE=sum(float(r['L_BCE_sum']) for r in values)/lc,
            raw_C3T_mean_per_update=mean([float(r['raw_C3T']) for r in values]),
            weighted_C3T_mean_per_update=mean([float(r['weighted_C3T']) for r in values]),
            audit_count=len(probes), CE_gradient_norm=mean([g['CE'] for g in grad]),
            weighted_KL_gradient_norm=mean([g['weighted_KL'] for g in grad]),
            combined_weighted_BCE_gradient_norm=mean([g['combined_weighted_BCE'] for g in grad]),
            applied_C3T_gradient_norm=mean([g['weighted_C3T'] for g in grad]),
            applied_BCE_C3T_cosine=mean(cs), potential_BCE_C3T_cosine=mean(potential_cs)))
    return dict(TRAIN_L_exposures=expected_l, TRAIN_U_exposures=int(exposures[~legal].sum()),
        potential_C3T_active_updates=UPDATES, applied_C3T_active_updates=applied,
        applied_C3T_active_fraction=applied/UPDATES, per_epoch=stages,
        gradient_audit_note='every100 and epoch-end; potential S-C C3T is not optimized',
        formal_seed=0, development_seed=True, TEST_opened=False)


def write_csv(path, rows):
    # Display artifacts may be regenerated; immutable raw metrics are never edited.
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--baseline-run', type=Path, default=BASELINE)
    parser.add_argument('--e3-run', type=Path, default=E3_RUN)
    args = parser.parse_args()
    out = args.run_dir.resolve()
    require((out/'evaluation/COMPLETE.json').exists(),
            'both final epoch20 arms must be evaluated before summary; no scores are available yet')
    from ..improvements_e3.summarize import checked_evaluation, row_for
    current = checked_evaluation(out, 'COMPLETE_PAIRED_RESAMPLING_FT0_FIXED_VAL')
    old = checked_evaluation(args.baseline_run, 'COMPLETE_ALL16_FIXED_FINAL_VAL', 'RESULTS_sha256')
    e3 = checked_evaluation(args.e3_run, 'COMPLETE_E3_FIXED_FINAL_VAL')
    complete = read_json(out/'evaluation/COMPLETE.json')
    require(complete['seal_sha256'] == sha(out/'evaluation/IDENTITY.json'), 'new final-model seal changed')
    seal = read_json(out/'evaluation/IDENTITY.json')
    old_seal = read_json(args.baseline_run/'evaluation/IDENTITY.json')
    e3_seal = read_json(args.e3_run/'evaluation/IDENTITY.json')
    require(sha(args.baseline_run/'evaluation/IDENTITY.json') ==
            read_json(args.baseline_run/'evaluation/COMPLETE.json')['final_models_seal_sha256']
            and sha(args.e3_run/'evaluation/IDENTITY.json') ==
            read_json(args.e3_run/'evaluation/COMPLETE.json')['seal_sha256'], 'old control seal changed')
    old_c = next(row for row in old_seal['models'] if row['arm'] == 'C' and row['seed'] == 0)
    old_ident = old_c['receipt']['identity']
    new_ident = seal['models'][0]['receipt']['identity']
    e3_ident = e3_seal['training_receipt']['identity']
    require(new_ident['experiment_source'] == experiment_source()
            and new_ident['StageA100_sha256'] == old_ident['StageA100_sha256'] == e3_ident['StageA100_sha256']
            and new_ident['input_sha256'] == old_ident['input_sha256'] == e3_ident['input_sha256']
            and new_ident['cache_sha256'] == old_ident['cache_sha256'] == e3_ident['cache_sha256'],
            'old/new groups differ in StageA, data or fixed two-view cache')
    require(len(current['per_seed']) == 2
            and {r['arm'] for r in current['per_seed']} == set(ARMS)
            and all(r['seed'] == 0 for r in current['per_seed']), 'unexpected experiment seeds/arms')
    rows = {'C': row_for(old, arm='C'), 'E3': row_for(e3, candidate='E3')}
    rows.update({r['arm']: r for r in current['per_seed']})
    metrics = [dict(method=name, seed=0, **{k: float(row[k]) for k in METRICS}) for name, row in rows.items()]
    require(all(math.isfinite(r[k]) for r in metrics for k in METRICS), 'nonfinite evaluation metric')
    deltas = []
    for a, b, interpretation in (
        ('S-E3', 'S-C', 'PRIMARY: paired C3T effect within new sampling'),
        ('S-C', 'C', 'descriptive: sampling changed'),
        ('S-E3', 'E3', 'descriptive: sampling changed'),
        ('E3', 'C', 'existing paired effect within old sampling')):
        deltas.append(dict(comparison=a+' - '+b, interpretation=interpretation,
            **{k: float(rows[a][k])-float(rows[b][k]) for k in METRICS}))
    deltas.append(dict(comparison='(S-E3 - S-C) - (E3 - C)',
        interpretation='exploratory sampling x C3T interaction; single FT0 seed',
        **{k: deltas[0][k]-deltas[3][k] for k in METRICS}))
    stages = []
    trace_summary = []
    for entry in seal['models']:
        directory = out/'finetune_seed0'/entry['arm']
        stats = read_json(directory/'RESAMPLING_COMPLETE.json')
        require(sha(directory/'TRAINING_COMPLETE.json') == stats['training_receipt_sha256']
                and sha(directory/'supervision_trace.csv') == stats['trace_sha256']
                and sha(directory/'diagnostics.csv') == stats['diagnostics_sha256'], 'TRAIN trace seal changed')
        stages.extend(stats['per_epoch'])
        trace_summary.append(dict(arm=entry['arm'], TRAIN_L_exposures=stats['TRAIN_L_exposures'],
            TRAIN_U_exposures=stats['TRAIN_U_exposures'],
            potential_C3T_active_updates=stats['potential_C3T_active_updates'],
            applied_C3T_active_updates=stats['applied_C3T_active_updates'],
            applied_C3T_active_fraction=stats['applied_C3T_active_fraction']))
    lines = ['# AwA2 TRAIN-L Resampling FT0 Results', '',
        'FT0为开发探索种子。固定epoch20、20epochs/9,320updates，无最佳checkpoint选择；没有运行FT1–FT3或打开TEST。所有五项指标及负向差值完整保留。', '',
        '| Method | '+' | '.join(k+' (%)' for k in METRICS)+' |', '|---|'+'---:|'*5]
    for r in metrics:
        lines.append('| '+r['method']+' | '+' | '.join(f'{r[k]:.4f}' for k in METRICS)+' |')
    lines.extend(['', '主要比较为新协议内S-E3−S-C。新旧组的实例曝光不同，跨协议差值只能描述，不可将S-E3−旧C归因于C3T。', '',
        '| Comparison (pp) | '+' | '.join(METRICS)+' |', '|---|'+'---:|'*5])
    for r in deltas:
        lines.append('| '+r['comparison']+' | '+' | '.join(f'{r[k]:+.4f}' for k in METRICS)+' |')
    negative = [k for k in METRICS if deltas[0][k] < 0]
    lines.extend(['', 'S-E3相对S-C下降的指标：'+('、'.join(negative) if negative else '无')+'。这是单开发种子的描述，不能认定稳定提升。', '',
        '| Arm | TRAIN-L exposures | TRAIN-U exposures | Potential C3T updates | Applied C3T updates | Applied fraction |',
        '|---|---:|---:|---:|---:|---:|'])
    for r in trace_summary:
        lines.append(f"| {r['arm']} | {r['TRAIN_L_exposures']} | {r['TRAIN_U_exposures']} | "
            f"{r['potential_C3T_active_updates']} | {r['applied_C3T_active_updates']} | {r['applied_C3T_active_fraction']:.4f} |")
    lines.extend(['', 'L/U损失按曝光样本数聚合；L BCE以每图85维平均。C3T按原有效triples均值，epoch按更新平均。梯度按每100更新及epoch末的固定audit汇总，不能当作所有更新的均值。S-C的potential方向仅供诊断，不进入优化。', '',
        '| Arm | Epoch | L CE | U CE | L KL | U KL | L BCE | Applied C3T norm | Applied BCE-C3T cosine |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
    for s in stages:
        cosine = '—' if s['applied_BCE_C3T_cosine'] is None else f"{s['applied_BCE_C3T_cosine']:.6g}"
        lines.append(f"| {s['arm']} | {s['epoch']} | "+' | '.join(f'{s[k]:.6g}' for k in
            ('L_CE', 'U_CE', 'L_KL', 'U_KL', 'L_BCE', 'applied_C3T_gradient_norm'))+f' | {cosine} |')
    lines.extend(['', '完整CE/BCE/KL/C3T梯度范数、监督覆盖和余弦见`training_diagnostics_by_epoch.csv`，逐更新记录见各组`supervision_trace.csv`，参数梯度路径见`diagnostics.csv`。', '',
        'Concept Accuracy是3700×85个二元槽预测正确比例；Concept Macro-F1按85概念宏平均，两者不能混用。阈值固定0.5；概念参考来自TRAIN-L150类级属性代理，不代表图像级属性真实性。任务Macro-F1及Balanced Accuracy沿用原实现。', '',
        '数据来源：', '', f'- 新结果：`{out}/evaluation/RESULTS.json`。',
        f'- 旧C：`{args.baseline_run}/evaluation/RESULTS.json`，seed0/armC。',
        f'- 旧E3：`{args.e3_run}/evaluation/RESULTS.json`，seed0/candidateE3。'])
    for name, data in (('metrics_FT0.csv', metrics), ('paired_deltas_FT0.csv', deltas),
                       ('training_diagnostics_by_epoch.csv', stages), ('supervision_counts.csv', trace_summary)):
        write_csv(out/name, data)
    (out/'AWA2_CONCEPT_RESAMPLING_RESULTS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    atomic_json(out/'SUMMARY.json', dict(metrics=metrics, paired_deltas=deltas,
        development_seed=True, primary_comparison='S-E3 - S-C',
        result_sha256=sha(out/'evaluation/RESULTS.json'), TEST_opened=False))
    print(out/'AWA2_CONCEPT_RESAMPLING_RESULTS.md', flush=True)


if __name__ == '__main__':
    main()
