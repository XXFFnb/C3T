"""Paired FT summaries, random-control comparisons and the preregistered primary screen."""
import math
from .common import (ARMS, BRANCHES, OUT, PRIMARY, RANDOM_SEEDS, SCHEMA, SEEDS, SETTINGS,
                     read, require, rows, sha, source_hashes, verify, write)

METRICS = ('accuracy_pct','macro_f1_pct','balanced_accuracy_pct','margin','concept_accuracy_pct',
           'concept_macro_f1_pct','concept_balanced_accuracy_pct','semantic_alignment','semantic_positive',
           'rival_alignment','rival_positive','worst_signed','corrected','worsened')
STRATA = ['model','control','fraction','random_seed','probability']


def aggregate(df):
    import numpy as np
    import pandas as pd
    keys = ['seed',*STRATA]
    expected = {(s,m,arm,f,r,mode) for s in SEEDS for m in ARMS for arm,f,r in SETTINGS for mode in BRANCHES}
    require(len(df) == len(expected) and set(df[keys].itertuples(index=False,name=None)) == expected,
            'missing or duplicate seed, condition, branch or random control')
    require(df.images.eq(1198).all() and df.valid_slots.gt(0).all() and df.valid_slots.nunique() == 1,
            'task or image-level concept denominator')
    base = df[df.control.eq('A')][['model','seed','probability',*METRICS]].rename(
        columns={m:m+'_original' for m in METRICS})
    paired = df.merge(base,on=['model','seed','probability'],validate='many_to_one')
    for m in METRICS:
        paired[m+'_delta'] = paired[m]-paired[m+'_original']
    require(np.allclose(paired.accuracy_pct_delta,100*(paired.corrected-paired.worsened)/paired.images,
                        rtol=0,atol=1e-10), 'transition/accuracy mismatch')
    zero = paired[paired.fraction.eq(0)]
    require(zero[['accuracy_pct_delta','concept_accuracy_pct_delta','corrected','worsened']].eq(0).all().all(),
            'zero-rotation decision mismatch')
    fields = [v for m in METRICS for v in (m,m+'_delta')]
    group = ['seed','model','probability','fraction']
    random = paired[paired.control.eq('C')].groupby(group,as_index=False)[fields].mean()
    random['control'], random['random_seed'] = 'C_mean5', -1
    seed_rows = pd.concat([paired[[*keys,*fields]],random[[*keys,*fields]]],ignore_index=True)
    groups = seed_rows.groupby(STRATA)
    summary = pd.concat([groups[fields].mean().add_suffix('_mean'),groups[fields].std(ddof=1).add_suffix('_sd'),
                         groups.size().rename('FTs')],axis=1)
    require(summary.FTs.eq(4).all(), 'four seeds per estimate')
    for metric in ('accuracy_pct','macro_f1_pct','balanced_accuracy_pct','margin','concept_accuracy_pct',
                   'semantic_alignment','rival_alignment'):
        vals = seed_rows[metric+'_delta']
        for name, signs in [('up',vals.gt(0)),('down',vals.lt(0)),('tie',vals.eq(0))]:
            summary[metric+'_'+name+'_FTs'] = signs.groupby([seed_rows[k] for k in STRATA]).sum()
    main = seed_rows[(seed_rows.model == 'M') & (seed_rows.probability == 'native_p') &
                     (seed_rows.fraction == PRIMARY)]
    semantic = main[main.control == 'B'].set_index('seed').sort_index()
    compare = pd.DataFrame(index=semantic.index)
    compare['semantic_gain_pp'] = semantic.accuracy_pct_delta
    compare['random_mean_gain_pp'] = main[main.control == 'C_mean5'].set_index('seed').accuracy_pct_delta
    compare['semantic_minus_random_pp'] = compare.semantic_gain_pp-compare.random_mean_gain_pp
    compare['reverse_gain_pp'] = main[main.control == 'D'].set_index('seed').accuracy_pct_delta
    compare['semantic_minus_reverse_pp'] = compare.semantic_gain_pp-compare.reverse_gain_pp
    compare['concept_change_pp'] = semantic.concept_accuracy_pct_delta
    for seed in RANDOM_SEEDS:
        random_run = main[(main.control == 'C') & (main.random_seed == seed)].set_index('seed')
        compare[f'semantic_minus_C{seed}_pp'] = semantic.accuracy_pct-random_run.accuracy_pct
    return seed_rows, summary.reset_index(), compare.reset_index()


def screen(compare):
    gain = float(compare.semantic_gain_pp.mean())
    wins = int((compare.semantic_gain_pp > 0).sum())
    over_random = float(compare.semantic_minus_random_pp.mean())
    concept = float(compare.concept_change_pp.mean())
    declines = int((compare.concept_change_pp < 0).sum())
    task = gain >= .5 and wins >= 3 and over_random > 0
    return dict(primary='M, semantic B, native recomputed p, f=0.25',accuracy_gain_pp=gain,
                improved_FTs=wins,semantic_minus_random_pp=over_random,
                better_than_random_FTs=int((compare.semantic_minus_random_pp > 0).sum()),
                concept_change_pp=concept, concept_decline_FTs=declines, accuracy_gate=gain >= .5, seed_gate=wins >= 3,
                random_gate=over_random > 0, concept_gate='nondecreasing_all_FTs' if declines == 0 else 'review_decline',
                decision='screen_met' if task and declines == 0 else ('concept_review_needed' if task else 'task_screen_not_met'))


def number(x):
    if x is None or x == '' or not math.isfinite(float(x)):
        return '—'
    return f'{float(x):.5f}'


def render(summary, compare, decision, phase1, audit):
    text = ['# Semantic Polarity Intervention Audit', '',
        '主比较为 M（C3T Top-3）、语义旋转 B、比例 0.25、原生重算 p，相对同一 FT 的原始模型 A。'
        '任务指标使用 VAL1198。概念准确率使用已封存 VAL1196 中 certainty-4 且一致的图像级回答。',
        '', '## 主比较', '',
        '|FT|准确率变化 pp|随机五方向均值变化 pp|语义减随机 pp|反向变化 pp|概念准确率变化 pp|',
        '|---:|---:|---:|---:|---:|---:|']
    for r in compare.itertuples():
        text.append(f'|{r.seed}|{r.semantic_gain_pp:.4f}|{r.random_mean_gain_pp:.4f}|'
                    f'{r.semantic_minus_random_pp:.4f}|{r.reverse_gain_pp:.4f}|{r.concept_change_pp:.4f}|')
    text += ['', f"准确率平均变化 {decision['accuracy_gain_pp']:.4f} pp，{decision['improved_FTs']}/4 FT 提升。"
             f"语义减随机 {decision['semantic_minus_random_pp']:.4f} pp，"
             f"{decision['better_than_random_FTs']}/4 FT 为正。概念准确率平均变化 {decision['concept_change_pp']:.4f} pp。",
             f"筛选记录为 `{decision['decision']}`，概念项为 `{decision['concept_gate']}`。"
             '任一 FT 概念准确率下降时保留原值供判断，原协议未指定可接受的退化幅度。筛选用于后续研究决策。',
             '', '## 原生路径和固定 p 辅助路径', '',
             '各行是四个 FT 的等权均值。C_mean5 在每个 FT 内先平均五个随机方向。'
             'R_align 和 R_sign 使用离线固定 B Top-3 对手，先逐图平均。正比例取值 0 到 1。',
             '同一端点的竞争方向与 rho 固定，Δgap 等于原始 worst_signed 减干预后 worst_signed。',
             '', '|模型|路径|对照|比例|Accuracy %|ΔAcc pp|Macro-F1 %|BalAcc %|margin|概念准确率 %|语义余弦|R_align|R_sign|worst_signed|Δgap|纠正/恶化均数|',
             '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    selected = summary[summary.control.isin(['A','B','D','C_mean5']) &
                       (summary.fraction.gt(0) | summary.control.eq('A'))]
    for r in selected.sort_values(['model','probability','fraction','control']).itertuples():
        vals = [r.accuracy_pct_mean,r.accuracy_pct_delta_mean,r.macro_f1_pct_mean,r.balanced_accuracy_pct_mean,
                r.margin_mean,r.concept_accuracy_pct_mean,r.semantic_alignment_mean,r.rival_alignment_mean,r.rival_positive_mean,
                r.worst_signed_mean,-r.worst_signed_delta_mean]
        text.append(f'|{r.model}|{r.probability}|{r.control}|{r.fraction}|'+'|'.join(map(number,vals))+
                    f'|{r.corrected_mean:.2f}/{r.worsened_mean:.2f}|')
    text += ['', '## 第一阶段的绝对几何量', '',
             '以下为 K=3 的 B→M 分组、M 的绝对指标。完整 B、D、M 及 K=5、10 见 phase1_absolute.csv。'
             '无共同支持的 margin 层缺少可比较估计。', '',
             '|结局|B margin 四分位|每 FT 图像数|rho|worst_signed|gap|','|---|---|---|---:|---:|---:|']
    for r in phase1:
        if str(r['K']) == '3' and r['endpoint'] == 'M':
            counts = '/'.join(str(r[f'FT{s}_images']) for s in SEEDS)
            vals = '|'.join(number(r[m]) for m in ('rho','worst_signed','gap'))
            text.append(f"|{r['group']}|{r['margin_quartile']}|{counts}|{vals}|")
    text += ['', f"概念评价覆盖 {audit['annotation']['covered_images']} 张有合格回答的图像、"
             f"{audit['annotation']['valid_slots']} 个有效位置。cross_seed_summary.csv 含全部随机种子、绝对指标、"
             '配对差及跨 FT 样本 SD。per_seed_metrics.csv 保留分母。四个 FT 共用验证图像。'
             '语义余弦衡量几何干预是否生效，分类变化才检验该干预的分类价值。']
    return '\n'.join(text)+'\n'


def main():
    import pandas as pd
    seal = read(OUT/'EVALUATION_COMPLETE.json')
    names = {'phase1_absolute.csv','per_seed_metrics.csv','evaluation_access.json','PREDICTIONS_COMPLETE.json'}
    require(seal['schema'] == SCHEMA and set(seal['sha256']) == names, 'incomplete scoring receipt')
    for name,h in seal['sha256'].items():
        verify(OUT/name,h)
    prediction = read(OUT/'PREDICTIONS_COMPLETE.json')
    verify(OUT/'config.json',prediction['sha256']['config.json'])
    require(read(OUT/'config.json')['sources'] == source_hashes(), 'changed source before summary')
    paired,summary,compare = aggregate(pd.read_csv(OUT/'per_seed_metrics.csv'))
    decision = screen(compare)
    outputs = {'paired_per_seed.csv':paired,'cross_seed_summary.csv':summary,'primary_M_comparisons.csv':compare}
    report_name = 'POLARITY_INTERVENTION_REPORT.md'
    markdown = render(summary,compare,decision,rows(OUT/'phase1_absolute.csv'),read(OUT/'evaluation_access.json'))
    for name,table in outputs.items():
        table.to_csv(OUT/(name+'.tmp'),index=False)
        (OUT/(name+'.tmp')).replace(OUT/name)
    (OUT/(report_name+'.tmp')).write_text(markdown,encoding='utf-8')
    (OUT/(report_name+'.tmp')).replace(OUT/report_name)
    write(OUT/'SCREEN.json',decision)
    write(OUT/'SUMMARY_COMPLETE.json',dict(schema=SCHEMA,sha256={n:sha(OUT/n) for n in (
        *outputs,report_name,'SCREEN.json','EVALUATION_COMPLETE.json')}))
    print(OUT/report_name)


if __name__ == '__main__':
    main()
