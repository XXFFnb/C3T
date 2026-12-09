"""Aggregate all fixed P1 interventions, including harmful outcomes and numerical failures."""
import argparse
import os
from pathlib import Path
import sys
from collections import defaultdict
from statistics import mean, stdev
from .common import (ROOT, DEFAULT, P0, METHODS, NAMES, PAIRS, BUDGETS, require, read, write,
                     rows, csv_write, sha, setup, ReadOnlyGuard, input_paths, identities)

METRICS = ('pre_accuracy_percent', 'post_accuracy_percent', 'accuracy_change_pp',
    'corrected_count', 'harmed_count', 'corrected_percent_all', 'harmed_percent_all',
    'correction_rate_initial_wrong_percent', 'harm_rate_initial_correct_percent',
    'pre_margin_mean', 'post_margin_mean', 'margin_change_mean', 'margin_increase_percent',
    'pre_macro_f1_percent', 'post_macro_f1_percent', 'macro_f1_change_pp',
    'pre_balanced_accuracy_percent', 'post_balanced_accuracy_percent', 'balanced_accuracy_change_pp',
    'actual_interventions_mean', 'no_candidate_percent', 'candidate_R_sign_percent', 'candidate_R_align',
    'selected_R_sign_percent', 'selected_R_align', 'sealed_P0_R_sign_percent', 'sealed_P0_R_align')


def summarize(data, group_fields, metrics=METRICS):
    grouped = defaultdict(list)
    for r in data:
        grouped[tuple(r[f] for f in group_fields)].append(r)
    result = []
    for key, group in grouped.items():
        for metric in metrics:
            values = [float(r[metric]) for r in group if r.get(metric) not in (None, '')]
            result.append(dict(zip(group_fields, key), metric=metric, seeds_available=len(values),
                mean=mean(values) if values else None, sample_sd=stdev(values) if len(values) > 1 else None,
                positive_seeds=sum(v > 0 for v in values), negative_seeds=sum(v < 0 for v in values),
                zero_seeds=sum(v == 0 for v in values)))
    return result


def pair_rows(per):
    lookup = {(r['partition'], r['budget'], r['stratum'], r['seed'], r['method']): r for r in per}
    paired = []
    for part in ['VAL1198', 'VAL1197', 'VAL1196']:
        for budget in BUDGETS:
            for stratum in ['all', 'model_initial_correct', 'model_initial_wrong', 'B_initial_correct', 'B_initial_wrong']:
                for seed in range(4):
                    for target, baseline in PAIRS:
                        a, b = lookup[part, budget, stratum, seed, target], lookup[part, budget, stratum, seed, baseline]
                        row = dict(partition=part, budget=budget, stratum=stratum, seed=seed,
                            contrast=target + '-' + baseline, shared_subgroup=stratum in ['all', 'B_initial_correct', 'B_initial_wrong'],
                            target_images=a['images'], baseline_images=b['images'])
                        for metric in METRICS:
                            av, bv = a.get(metric), b.get(metric)
                            row[metric] = float(av) - float(bv) if av is not None and bv is not None else None
                        paired.append(row)
    return paired


def fmt(row, digits=3):
    if row is None or row['mean'] in (None, ''):
        return 'NA'
    sd = row['sample_sd']
    return f"{float(row['mean']):.{digits}f} ± {float(sd):.{digits}f}" if sd not in (None, '') else f"{float(row['mean']):.{digits}f} (SD unavailable)"


def report_text(summary, paired_summary, numerical, inconsistencies, out):
    s = {(r['partition'], int(r['budget']), r['stratum'], r['method'], r['metric']): r for r in summary}
    p = {(r['partition'], int(r['budget']), r['stratum'], r['contrast'], r['metric']): r for r in paired_summary}
    lines = ['# CUB Concept Intervention Behavior (P1)', '',
        '**状态：CPU 离线评价完成；固定 StageA0 / FT0–FT3 / epoch20，未训练、未使用 GPU、未打开 TEST。**', '',
        '本报告是 **proxy-based oracle intervention**。真实类别仅用于离线 oracle；替换值来自封存 TRAIN-L600 的类级属性代理，'
        '不是图像级属性真值。不能解释为图像级因果忠实性。', '',
        '## 冻结协议', '',
        '- 每个 seed 使用该 B 历史预测中最高分的非真实 rival；分数平局按类别 ID。候选为 P0 可靠且真实类/竞争类代理相反的概念。',
        '- 按封存 P0 B 的 |q| 降序，平局按零起始概念 ID；四方法共享同一排序、rival 和图像。固定报告干预 1/3/5 个概念，不选择最佳数量。',
        '- 概念生成器在每图/模型仅重放一次，复用既有 pool512 与 DINO 特征；干预时仅计算原生 CEM 混合表示与冻结线性 head。'
        '其余概率、正负 contexts 与所有参数固定；不重跑生成器。',
        '- 无候选时执行 no-op 并保留图像；不足请求数时使用全部候选。实际干预数量、无候选率均写入 CSV。',
        '- VAL1197 仅去除 3310；VAL1196 仅去除 3310、10474。排序先在原始图像上确定，再统一施加离线 mask。',
        '- 干预前后都使用同一 FP32 CPU CEM/head 路径。历史 GPU 准确率只交叉核对，未把 CPU 干预 logit 增量叠加到历史 GPU logits。',
        '- Overall 为正确数/图像数；Macro-F1 固定 200 类（zero division=0）；Balanced Accuracy 为有真实标签支持的类别 recall 均值。'
        '三个完整 VAL 分区均要求 200 类有支持，子组另报支持类别数。所有百分比变化单位为 pp。',
        '- 每个 FT seed 独立统计，再取四 seed 等权 mean ± sample SD（ddof=1）。四种子共享图像和 StageA0，不是四份独立数据集。', '',
        r'\[z_k=p_ke_k^++(1-p_k)e_k^-;\quad p_k\leftarrow a_{y,k}\;(k\in S_i).\]',
        r'\[\Delta m_{y,r}=\sum_{k\in S_i}(a_{y,k}-p_k)(W_{y,k}-W_{r,k})^\top(e_k^+-e_k^-).\]', '',
        '对可靠二元相反代理，a_y-p 与 t 同号或为零。因此正向极性可支持固定 rival margin 的变化；'
        '但不保证任意其他竞争类别的 margin、最终多类准确率或跨图像的因果解释。', '',
        '## 四种子主要结果', '',
        '以下全部为同一 CPU 路径。CSV 保留每个 seed、每个干预数、每个分区和全部子组。', '',
        '| VAL | # concepts | Method | Acc before (%) | Acc after (%) | ΔAcc (pp) | ΔMacro-F1 (pp) | ΔBalanced (pp) | Δmargin |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    main_metrics = ['pre_accuracy_percent', 'post_accuracy_percent', 'accuracy_change_pp', 'macro_f1_change_pp', 'balanced_accuracy_change_pp', 'margin_change_mean']
    for part in ['VAL1198', 'VAL1197', 'VAL1196']:
        for budget in BUDGETS:
            for arm in METHODS:
                values = [fmt(s[part, budget, 'all', arm, m]) for m in main_metrics]
                lines.append('| ' + ' | '.join([part, str(budget), NAMES[arm], *values]) + ' |')
    lines += ['', '## 修正错误与新增错误', '',
        'Counts 为每 seed 的样本数再跨 seed 统计；不只展示成功案例。初始正确/错误按每个模型干预前 CPU 决策划分。', '',
        '| VAL | # | Method | Wrong→correct | Correct→wrong | Correction / initial wrong (%) | Harm / initial correct (%) | Actual concepts mean | No candidate (%) |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for part in ['VAL1198', 'VAL1197', 'VAL1196']:
        for budget in BUDGETS:
            for arm in METHODS:
                ms = ['corrected_count', 'harmed_count', 'correction_rate_initial_wrong_percent', 'harm_rate_initial_correct_percent', 'actual_interventions_mean', 'no_candidate_percent']
                lines.append('| ' + ' | '.join([part, str(budget), NAMES[arm], *[fmt(s[part, budget, 'all', arm, m]) for m in ms]]) + ' |')
    lines += ['', '## 同种子方法配对', '',
        'Δpost 是干预后方法间差值；Δgain 是两方法各自干预前后增量的差值。两者分别报告，避免把更高起点当成干预收益。'
        '新增错误差值 <0 才表示新增错误更少。positive seeds 只是数值为正的种子数，不是统一的有利方向。', '',
        '| VAL | # | Contrast | Δpost Acc (pp) | Δgain Acc (pp) | Δharmed count | Δmargin gain | ΔMacro-F1 gain | ΔBalanced gain | Positive Δgain seeds |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for part in ['VAL1198', 'VAL1197', 'VAL1196']:
        for budget in BUDGETS:
            for a, b in PAIRS:
                contrast = a + '-' + b
                ms = ['post_accuracy_percent', 'accuracy_change_pp', 'harmed_count', 'margin_change_mean', 'macro_f1_change_pp', 'balanced_accuracy_change_pp']
                r = p[part, budget, 'all', contrast, 'accuracy_change_pp']
                lines.append('| ' + ' | '.join([part, str(budget), NAMES[a] + ' − ' + NAMES[b],
                    *[fmt(p[part, budget, 'all', contrast, m]) for m in ms], f"{r['positive_seeds']}/4"]) + ' |')
    lines += ['', '## 五项研究问题的直接回答', '',
        '下列按预先固定的 3 个 VAL mask × 3 个干预数量分别计数，仅描述方向；这些 9 个单元不是独立实验，也不据此选择最优设置。', '']
    for a, b in PAIRS:
        contrast = a + '-' + b
        cells = [(part, budget) for part in ['VAL1198', 'VAL1197', 'VAL1196'] for budget in BUDGETS]
        metric_mean = lambda cell, metric: float(p[cell[0], cell[1], 'all', contrast, metric]['mean'])
        better_gain = sum(metric_mean(cell, 'accuracy_change_pp') > 0 for cell in cells)
        less_harm = sum(metric_mean(cell, 'harmed_count') < 0 for cell in cells)
        better_margin = sum(metric_mean(cell, 'margin_change_mean') > 0 for cell in cells)
        polarity_and_gain = sum(metric_mean(cell, 'sealed_P0_R_sign_percent') > 0 and
                                metric_mean(cell, 'accuracy_change_pp') > 0 for cell in cells)
        discordant = sum(metric_mean(cell, 'sealed_P0_R_sign_percent') > 0 and
                         metric_mean(cell, 'post_accuracy_percent') < 0 for cell in cells)
        lines.append(f'- {NAMES[a]} − {NAMES[b]}：干预 Accuracy 增量更大 {better_gain}/9；新增错误更少 {less_harm}/9；'
                     f'固定 rival margin 增量更大 {better_margin}/9；R_sign 与干预增量同时更大 {polarity_and_gain}/9；'
                     f'R_sign 更高但干预后 Accuracy 更低 {discordant}/9。完整数值及逐 seed 的反例均保留。')
    lines += ['', '“更能受益”依据配对的干预前后增量差判断，不能仅凭干预后准确率更高。'
        '新增错误同时报告绝对数量与初始正确样本中的比例；两方法起点不同，因此另提供共享 B 正确/错误子组。', '',
        '## 初始正确/错误子组', '',
        '`per_seed.csv` / `summary.csv` 完整报告 all、model_initial_correct、model_initial_wrong，另有 B_initial_correct / B_initial_wrong 共同子组。'
        '前两种模型子组成员随模型变化，方法间子组差值只能描述，不能称为同图像配对；B 子组在同 seed 的四方法间完全共享。'
        '空子组及无初始错误/正确的比例写 NA，保留分母信息，未以 0 冒充有定义的比例。', '',
        '## 极性与干预行为', '',
        '固定 B Top1 有效槽的封存 P0 R_sign/R_align 与每个干预结果连接，候选槽和被干预槽也分别统计。'
        'P0 Top3 rival 不是本次干预的选概念规则。`polarity_behavior_consistency.csv` 保存所有预设配对的极性、准确率及 margin 方向。', '']
    for part in ['VAL1198', 'VAL1197', 'VAL1196']:
        for budget in BUDGETS:
            for a, b in PAIRS:
                contrast = a + '-' + b
                get = lambda m: p[part, budget, 'all', contrast, m]
                lines.append(f"- {part}, {budget} concepts, {NAMES[a]} − {NAMES[b]}: "
                    f"P0 ΔR_sign={fmt(get('sealed_P0_R_sign_percent'))} pp; Δpost Acc={fmt(get('post_accuracy_percent'))} pp; "
                    f"Δintervention gain={fmt(get('accuracy_change_pp'))} pp; Δmargin gain={fmt(get('margin_change_mean'))}.")
    bad = [r for r in inconsistencies if r['higher_polarity_but_lower_post_accuracy']]
    badgain = [r for r in inconsistencies if r['higher_polarity_but_lower_accuracy_gain']]
    lines += ['', f'逐 seed 预设比较中，极性更高而干预后准确率更低有 {len(bad)} 个单元；极性更高但干预准确率增量更低有 {len(badgain)} 个单元。'
        '这些单元共享图像且跨分区/干预数重复，不能当成独立事件做推断。下降项全部保留。', '',
        '## 数值审计', '',
        '| Endpoint | max abs logit CPU−GPU | max abs p CPU−GPU | Original logit tolerance met | Original p tolerance met | Changed GPU decisions | CPU vs sealed P0 changed decisions |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for key, r in numerical.items():
        g, old = r['historical_GPU'], r['sealed_P0_CPU']
        lines.append(f"| {key} | {g['max_abs_logits']:.8f} | {g['max_abs_probabilities']:.8f} | {g['logit_tolerance_met']} | "
            f"{g['probability_tolerance_met']} | {g['changed_predictions']} | {old['changed_predictions']} |")
    lines += ['', '原始 GPU 容差固定为 logits atol=0.0003、rtol=1e-5；probabilities atol=3e-6、rtol=0。'
        '未扩大容差。完整 changed image IDs、前后类别、CPU 相对封存 P0 的差异、解析 margin 公式误差写入 NUMERICAL_AUDIT.json。'
        'GPU 回放失败时本报告仅支持已声明 CPU 路径下的行为分析，不能宣称精确复现历史 GPU 干预。', '',
        '## 局限与结论边界', '',
        '- 上游 binary 112 class-level proxy 原始生成链仍未解决；合法 TRAIN-L600 引用权限已核对，但不能排除代理在上游曾使用 VAL/TEST 信息。',
        '- 历史 TEST 已暴露，不可称全新独立盲测；本次不读取 TEST、VAL 概念标签或原始属性文件。',
        '- oracle 使用真实类别和类级代理，不衡量图像级属性干预的因果忠实性。固定 B 的 |q| 排序可能偏向 B，按用户预设固定并完整披露。',
        '- R_sign/R_align 与行为之间的关联不能证明因果；干预后准确率、干预收益、修正数与新增错误必须联合解释。'
        '本次不修改模型、阈值、checkpoint、概念子集或干预数量，不从不利结果反向调参。', '',
        '## 文件与复现', '',
        f'独立输出目录：`{out.relative_to(ROOT)}`。完整逐种子 `per_seed.csv`、`paired_per_seed.csv`，四种子 `summary.csv`、'
        '`paired_summary.csv`，逐图 `per_image.csv`；历史 GPU 交叉核对 `historical_GPU_baseline.csv`；'
        '`fixed_B_selections.csv` / `VAL_masks.csv` 记录统一概念和样本。PDF/SVG 位于 `figures/`。'
        '英文表格 `supplement_tables.tex` 与分析 `supplement_analysis.tex` 由真实结果生成。', '',
        '```bash', 'cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS',
        f"CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_concept_intervention.summarize --run-dir {out.relative_to(ROOT)}",
        f"CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_concept_intervention.validate --run-dir {out.relative_to(ROOT)}", '```', '']
    return '\n'.join(lines)


def latex_text(summary, paired_summary):
    lookup = {(r['partition'], int(r['budget']), r['stratum'], r['method'], r['metric']): r for r in summary}
    lines = ['% Requires booktabs; standalone supplement snippet, never edits the manuscript.',
        '% Values are FP32 CPU proxy-oracle results; original GPU replay tolerances were not relaxed.']
    for part in ['VAL1198', 'VAL1197', 'VAL1196']:
        lines += [r'\begin{table*}[t]', r'\centering\small',
            r'\begin{tabular}{rlrrrrrr}\toprule',
            r'$K$ & Method & Pre Acc & Post Acc & $\Delta$Acc & Wrong$\to$right & Right$\to$wrong & $\Delta m$ \\ \midrule']
        for budget in BUDGETS:
            for arm in METHODS:
                ms = ['pre_accuracy_percent', 'post_accuracy_percent', 'accuracy_change_pp', 'corrected_count', 'harmed_count', 'margin_change_mean']
                vals = ['$' + fmt(lookup[part, budget, 'all', arm, m]).replace(' ± ', r'\pm ') + '$' for m in ms]
                lines.append(' & '.join([str(budget), NAMES[arm], *vals]) + r' \\')
        lines += [r'\bottomrule\end{tabular}',
            r'\caption{' + part + ': TRAIN-L600 class-proxy oracle interventions. Four FT seeds; mean and sample SD. '
            'All methods share same-seed B rivals and concept ordering. Accuracy is in percent, changes in percentage points. '
            'These are CPU results; historical GPU replay tolerance failures are disclosed separately.}', r'\end{table*}', '']
        lines += [r'\begin{table*}[t]', r'\centering\small', r'\begin{tabular}{rlrr}\toprule',
            r'$K$ & Method & $\Delta$ Task Macro-F1 (pp) & $\Delta$ Balanced Acc (pp) \\ \midrule']
        for budget in BUDGETS:
            for arm in METHODS:
                vals = ['$' + fmt(lookup[part, budget, 'all', arm, m]).replace(' ± ', r'\pm ') + '$'
                        for m in ['macro_f1_change_pp', 'balanced_accuracy_change_pp']]
                lines.append(' & '.join([str(budget), NAMES[arm], *vals]) + r' \\')
        lines += [r'\bottomrule\end{tabular}', r'\caption{' + part + ': Additional task metrics for all fixed intervention budgets. '
                  'Four-seed mean and sample SD; negative changes are retained.}', r'\end{table*}', '']
    lines += ['% Complete metric/stratum/paired statistics are provided in CSV, including every negative change.',
              r'\begin{table*}[t]', r'\centering\scriptsize', r'\begin{tabular}{rlrrrrr}\toprule',
              r'VAL & $K$ / contrast & $\Delta$Post Acc & $\Delta$Acc gain & $\Delta$New errors & $\Delta$Macro-F1 gain & $\Delta$Balanced gain \\ \midrule']
    paired_lookup = {(r['partition'], int(r['budget']), r['stratum'], r['contrast'], r['metric']): r for r in paired_summary}
    for part in ['VAL1198', 'VAL1197', 'VAL1196']:
        for budget in BUDGETS:
            for a, b in PAIRS:
                vals = ['$' + fmt(paired_lookup[part, budget, 'all', a+'-'+b, metric]).replace(' ± ', r'\pm ') + '$'
                        for metric in ['post_accuracy_percent', 'accuracy_change_pp', 'harmed_count',
                                       'macro_f1_change_pp', 'balanced_accuracy_change_pp']]
                lines.append(' & '.join([part, f'{budget} / {NAMES[a]}$-${NAMES[b]}', *vals]) + r' \\')
    lines += [r'\bottomrule\end{tabular}', r'\caption{Same-seed paired differences. Post-intervention accuracy and intervention '
              'gain are distinct quantities. All accuracy/F1 changes are in percentage points. New-error differences '
              'are counts; a negative value means fewer new errors.}', r'\end{table*}']
    analysis = [r'\paragraph{Concept intervention behavior.}',
        'We evaluate proxy-based oracle interventions rather than image-level ground-truth or causal interventions. '
        'For each fine-tuning seed, the frozen B model supplies a shared highest-scoring non-ground-truth rival and a shared '
        'concept ordering by absolute margin sensitivity. Concept values are replaced only by TRAIN-L600-derived class proxies; '
        'contexts and the task head remain fixed. We report all intervention budgets (1, 3, 5) and all three validation masks. '
        'Means and sample standard deviations are computed over four paired seeds that share the same images and StageA0.']
    for budget in BUDGETS:
        for arm in METHODS:
            get = lambda m: lookup['VAL1196', budget, 'all', arm, m]
            analysis.append(f"On VAL1196 with {budget} concepts, {NAMES[arm]} changes accuracy by "
                f"${fmt(get('accuracy_change_pp')).replace(' ± ', chr(92)+'pm ')}$ percentage points, with "
                f"${fmt(get('corrected_count')).replace(' ± ', chr(92)+'pm ')}$ corrected errors and "
                f"${fmt(get('harmed_count')).replace(' ± ', chr(92)+'pm ')}$ newly introduced errors.")
    for r in paired_summary:
        if r['partition'] == 'VAL1196' and r['stratum'] == 'all' and r['metric'] in ['post_accuracy_percent', 'accuracy_change_pp']:
            meaning = 'post-intervention accuracy' if r['metric'] == 'post_accuracy_percent' else 'intervention accuracy gain'
            analysis.append(f"For {r['budget']} concepts, the paired {r['contrast']} difference in {meaning} is "
                f"${fmt(r).replace(' ± ', chr(92)+'pm ')}$ percentage points ({r['positive_seeds']}/4 positive seeds).")
    analysis += [r'\paragraph{Limitations.}',
        'CPU outputs are audited against historical GPU predictions using the original logit tolerances '
        r'($\mathrm{atol}=0.0003$, $\mathrm{rtol}=10^{-5}$) and probability tolerance ($\mathrm{atol}=3\times10^{-6}$). '
        'A tolerance failure is not relabelled as exact reproduction. Pre/post changes use the same CPU path; '
        'historical GPU baselines are reported separately. Improved fixed-rival polarity does not guarantee multiclass '
        'accuracy improvement. Proxy generation upstream of the authorized TRAIN-L600 reference remains unresolved, '
        'and historical TEST was previously exposed. These results do not establish image-level causal faithfulness or the absence of all leakage.']
    return '\n'.join(lines) + '\n', '\n\n'.join(analysis) + '\n'


def figures(summary, out, synthetic=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lookup = {(r['partition'], int(r['budget']), r['stratum'], r['method'], r['metric']): r for r in summary}
    target = out / 'figures'
    target.mkdir(exist_ok=True)
    ms = [('post_accuracy_percent', 'Post-intervention accuracy (%)'), ('accuracy_change_pp', 'Accuracy change (pp)'),
          ('harm_rate_initial_correct_percent', 'New errors / initially correct (%)'), ('margin_change_mean', 'True vs fixed-rival margin change')]
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), squeeze=False, constrained_layout=True)
    for i, part in enumerate(['VAL1198', 'VAL1197', 'VAL1196']):
        for j, (metric, label) in enumerate(ms):
            ax = axes[i, j]
            for arm, color in zip(METHODS, ['#3973ac', '#d38726', '#408b59', '#b34468']):
                rs = [lookup[part, b, 'all', arm, metric] for b in BUDGETS]
                ax.errorbar(BUDGETS, [r['mean'] for r in rs], yerr=[r['sample_sd'] for r in rs],
                            marker='o', capsize=2, label=NAMES[arm], color=color)
            ax.set_xticks(BUDGETS)
            ax.set_xlabel('Number of intervened concepts')
            ax.set_title(part + ' — ' + label)
            ax.grid(alpha=.2)
            if metric in ['accuracy_change_pp', 'margin_change_mean']:
                ax.axhline(0, color='gray', linewidth=.8)
    axes[0, 0].legend(fontsize=8)
    title = ('SYNTHETIC SMOKE FIXTURE — NOT EXPERIMENT RESULTS' if synthetic else
             'TRAIN-L600 class-proxy oracle; shared B selection; four-seed mean ± sample SD; CPU')
    fig.suptitle(title, fontsize=11)
    for suffix in ['pdf', 'svg']:
        prefix = 'SYNTHETIC_ONLY_intervention_curves' if synthetic else 'intervention_curves'
        fig.savefig(target / (prefix + '.' + suffix))
    plt.close(fig)


def run(args):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', "launch with CUDA_VISIBLE_DEVICES=''")
    out = setup(args.run_dir)
    complete = read(out / 'EVALUATION_COMPLETE.json')
    require(complete['status'] == 'COMPLETE' and complete['GPU_used'] is False and complete['TEST_opened'] is False, 'completed CPU P1 evaluation required')
    inputs = input_paths(identities())
    guard = ReadOnlyGuard(out, inputs, publish=True)
    sys.addaudithook(guard.hook)
    for name, digest in complete['artifact_sha256'].items():
        require(sha(out / name) == digest, 'P1 evaluation artifact seal ' + name)
    frozen_inputs = read(out / 'INPUT_SHA256.json')
    require(all(sha(ROOT / p) == v for p, v in frozen_inputs.items()), 'source inputs unchanged')
    import numpy as np
    from .core import aggregate_endpoint, task_metrics
    from .evaluate import p0_data
    per, images, historical_rows = [], [], []
    for seed in range(4):
        with np.load(out / f'seed{seed}_B.npz', allow_pickle=False) as z:
            base_correct = z['before_logits'].argmax(1) == z['labels']
            reference_ids = z['image_ids'].copy()
            reference_chosen = z['chosen_concepts'].copy()
        for arm in METHODS:
            with np.load(out / f'seed{seed}_{arm}.npz', allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
            require(np.array_equal(reference_ids, data['image_ids']) and np.array_equal(reference_chosen, data['chosen_concepts']), 'shared intervention images/concepts')
            p0 = p0_data(f'seed{seed}_{arm}', data['image_ids'], data['labels'])
            parts = {'VAL1198': np.ones(len(reference_ids), bool), 'VAL1197': reference_ids.astype(str) != '3310',
                     'VAL1196': ~np.isin(reference_ids.astype(str), ['3310', '10474'])}
            own_correct = data['before_logits'].argmax(1) == data['labels']
            strata = {'all': np.ones(len(reference_ids), bool), 'model_initial_correct': own_correct,
                      'model_initial_wrong': ~own_correct, 'B_initial_correct': base_correct,
                      'B_initial_wrong': ~base_correct}
            for r in aggregate_endpoint(data, base_correct):
                r.update(seed=seed, method=arm)
                mask = p0['mask'][:, 0] & (parts[r['partition']] & strata[r['stratum']])[:, None]
                r['sealed_P0_R_sign_percent'] = float(100 * (p0['signed_q'][:, 0][mask] > 0).mean()) if mask.any() else None
                r['sealed_P0_R_align'] = float(p0['alignment'][:, 0][mask].mean()) if mask.any() else None
                per.append(r)
            y, rival = data['labels'], data['rival']
            pre = data['before_logits'].argmax(1)
            idx = np.arange(len(y))
            margin0 = data['before_logits'][idx, y].astype(np.float64) - data['before_logits'][idx, rival]
            for part, keep in parts.items():
                m = task_metrics(y[keep], data['historical_GPU_logits'][keep].argmax(1))
                historical_rows.append(dict(partition=part, seed=seed, method=arm, **m))
            for j, budget in enumerate(BUDGETS):
                pred = data['after_logits'][j].argmax(1)
                margin1 = data['after_logits'][j, idx, y].astype(np.float64) - data['after_logits'][j, idx, rival]
                for i, image_id in enumerate(reference_ids.astype(str)):
                    images.append(dict(seed=seed, method=arm, budget=budget, image_id=image_id,
                        true_class=int(y[i]), rival_class=int(rival[i]), pre_prediction=int(pre[i]), post_prediction=int(pred[i]),
                        initial_correct=bool(pre[i] == y[i]), post_correct=bool(pred[i] == y[i]),
                        corrected=bool(pre[i] != y[i] and pred[i] == y[i]), harmed=bool(pre[i] == y[i] and pred[i] != y[i]),
                        pre_margin=float(margin0[i]), post_margin=float(margin1[i]), margin_change=float(margin1[i]-margin0[i]),
                        candidates=int(data['candidate_count'][i]), actual_interventions=int(min(budget, data['candidate_count'][i])),
                        VAL1197=bool(image_id != '3310'), VAL1196=bool(image_id not in ['3310', '10474'])))
    paired = pair_rows(per)
    summary = summarize(per, ['partition', 'budget', 'stratum', 'method'])
    paired_summary = summarize(paired, ['partition', 'budget', 'stratum', 'contrast'])
    consistency = []
    for r in paired:
        if r['stratum'] == 'all':
            consistency.append(dict(partition=r['partition'], budget=r['budget'], seed=r['seed'], contrast=r['contrast'],
                polarity_delta_pp=r['sealed_P0_R_sign_percent'], alignment_delta=r['sealed_P0_R_align'],
                post_accuracy_delta_pp=r['post_accuracy_percent'], accuracy_gain_delta_pp=r['accuracy_change_pp'],
                harmed_count_delta=r['harmed_count'], margin_gain_delta=r['margin_change_mean'],
                higher_polarity_but_lower_post_accuracy=bool(r['sealed_P0_R_sign_percent'] > 0 and r['post_accuracy_percent'] < 0),
                higher_polarity_but_lower_accuracy_gain=bool(r['sealed_P0_R_sign_percent'] > 0 and r['accuracy_change_pp'] < 0)))
    outputs = {'per_seed.csv': per, 'summary.csv': summary, 'paired_per_seed.csv': paired, 'paired_summary.csv': paired_summary,
               'per_image.csv': images, 'historical_GPU_baseline.csv': historical_rows,
               'polarity_behavior_consistency.csv': consistency}
    for name, content in outputs.items():
        csv_write(out / name, content)
    text = report_text(summary, paired_summary, read(out / 'NUMERICAL_AUDIT.json'), consistency, out)
    (out / 'CUB_CONCEPT_INTERVENTION_REPORT.md').write_text(text, encoding='utf-8')
    (ROOT / 'CUB_CONCEPT_INTERVENTION_REPORT.md').write_text(text, encoding='utf-8')
    tex, analysis = latex_text(summary, paired_summary)
    (out / 'supplement_tables.tex').write_text(tex, encoding='utf-8')
    (out / 'supplement_analysis.tex').write_text(analysis, encoding='utf-8')
    figures(summary, out)
    require(all(sha(ROOT / p) == v for p, v in frozen_inputs.items()), 'sealed inputs changed while summarizing')
    names = list(outputs) + ['CUB_CONCEPT_INTERVENTION_REPORT.md', 'supplement_tables.tex', 'supplement_analysis.tex',
                            'figures/intervention_curves.pdf', 'figures/intervention_curves.svg']
    write(out / 'SUMMARY_COMPLETE.json', dict(status='COMPLETE', artifact_sha256={n: sha(out / n) for n in names},
        GPU_used=False, TEST_opened=False, sample_SD_ddof=1, independent_seed_images_claimed=False,
        evaluation_receipt_sha256=sha(out / 'EVALUATION_COMPLETE.json')))
    print('SUMMARY_COMPLETE', out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=DEFAULT)
    run(p.parse_args())


if __name__ == '__main__':
    main()
