"""Validate the sealed run, pair identical image strata and summarize FT seeds equally."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from cub_heldout_polarity.common import require, read, sha, write
from .distribution import DESCRIPTORS, HITS, LEVELS, RATES, VARIABLES
from .inputs import ARMS, KS, OUT, SCHEMA, SEEDS
from .math import METRICS
from .run import CORE_FILES

IMAGE_METRICS = (*METRICS, *DESCRIPTORS)
GROUP = ['K', 'outcome', 'quartile', 'n']
IMAGE_KEY = ['seed', 'K', 'image', 'arm']
ARM_KEY = ['seed', 'K', 'arm']


def validate_tables(df, distribution, ids):
    require(len(set(ids)) == len(ids) and len(ids) > 0, 'unique image IDs')
    require(not df.duplicated(IMAGE_KEY+['n']).any(), 'duplicate image stratum')
    all_images = df[df.n.eq('all')]
    expected = pd.MultiIndex.from_product([SEEDS, KS, ids, ARMS], names=IMAGE_KEY)
    require(all_images.set_index(IMAGE_KEY).index.sort_values().equals(expected.sort_values()), 'image coverage')
    detail = df[~df.n.eq('all')]
    n = pd.to_numeric(detail.n, errors='raise')
    require(((n >= 2) & (n <= detail.K) & (detail.positions > 0)).all(), 'invalid rival-count stratum')
    indexed = all_images.set_index(IMAGE_KEY)
    sums = detail.groupby(IMAGE_KEY)[['positions', *HITS]].sum()
    require(sums.index.isin(indexed.index).all() and
            np.array_equal(sums.reindex(indexed.index, fill_value=0), indexed[['positions', *HITS]]),
            'rival strata must partition image support and threshold hits')
    require(df.positions.between(0,112).all() and df.quartile.isin([1,2,3,4]).all(), 'image denominator or margin bin')
    reference = indexed[['margin','quartile','D_outcome','M_outcome']].reindex(df.set_index(IMAGE_KEY).index)
    require(np.array_equal(reference.to_numpy(), df[reference.columns].to_numpy()), 'stratum metadata')
    observed = df.positions.gt(0)
    require(np.isfinite(df.loc[observed, IMAGE_METRICS].to_numpy()).all() and
            df.loc[~observed, IMAGE_METRICS].isna().all().all(), 'undefined image metrics')
    for rate, hits in zip(RATES, HITS):
        require(((df[hits] >= 0) & (df[hits] <= df.positions)).all() and
                np.allclose(df.loc[observed, rate], df.loc[observed, hits]/df.loc[observed, 'positions'],
                            atol=1e-14, rtol=0), 'image threshold counts '+rate)

    pooled = distribution.set_index(ARM_KEY).sort_index()
    sums = all_images.groupby(ARM_KEY)[['positions', *HITS]].sum().sort_index()
    require(pooled.index.equals(sums.index) and np.array_equal(sums, pooled[sums.columns]), 'pooled counts')
    eligible = all_images.assign(eligible=all_images.positions.gt(0)).groupby(ARM_KEY).eligible.sum()
    require(eligible.equals(pooled.eligible_images.rename('eligible')), 'eligible image counts')
    positive = pooled.positions.gt(0)
    require(np.isfinite(pooled.loc[positive, DESCRIPTORS].to_numpy()).all() and
            pooled.loc[~positive, DESCRIPTORS].isna().all().all(), 'undefined pooled descriptors')
    for rate, hits in zip(RATES, HITS):
        require(np.allclose(pooled.loc[positive, rate], pooled.loc[positive, hits]/pooled.loc[positive, 'positions'],
                            atol=1e-14, rtol=0), 'pooled threshold counts '+rate)


def summarize_pairs(df):
    keys = ['seed','image','K','n']
    base = df[df.arm == 'B']
    tables = []
    columns = [m+s for m in IMAGE_METRICS for s in ('','_B','_delta')]
    for arm in ARMS[1:]:
        paired = df[df.arm == arm].merge(base, on=keys, suffixes=('', '_B'), how='outer',
                                        validate='one_to_one', indicator=True)
        require(paired['_merge'].eq('both').all() and all(paired[f].equals(paired[f+'_B'])
                for f in ('positions','margin','quartile','D_outcome','M_outcome')), 'shared paired image strata')
        for m in IMAGE_METRICS:
            paired[m+'_delta'] = paired[m] - paired[m+'_B']
        for by_outcome in (False, True):
            for by_margin in (False, True):
                frame = paired.assign(outcome=paired[arm+'_outcome'] if by_outcome else 'all',
                                      quartile=paired.quartile.astype(str) if by_margin else 'all')
                groups = frame.groupby(GROUP+['seed'], sort=False)
                seeds = groups[columns].mean()
                seeds['eligible_images'] = groups['rho'].count()
                seeds['images_in_stratum'] = groups.size()
                overall = seeds.groupby(level=GROUP, sort=False)
                wide = seeds.unstack('seed')
                wide.columns = [f'ft{s}_{field}' for field, s in wide.columns]
                blocks = [wide, overall[columns].mean().add_suffix('_mean'),
                          overall[columns].std(ddof=1).add_suffix('_sd'),
                          overall.rho.count().rename('seeds_observed')]
                deltas = seeds[[m+'_delta' for m in IMAGE_METRICS]].set_axis(IMAGE_METRICS, axis=1)
                for suffix, direction in [('positive', deltas.gt(0)), ('negative', deltas.lt(0)), ('ties', deltas.eq(0))]:
                    blocks.append(direction.groupby(level=GROUP).sum().add_suffix('_'+suffix+'_seeds'))
                wide_summary = pd.concat(blocks, axis=1).copy()
                tables.append(wide_summary.assign(arm=arm).reset_index())
    contrasts = ('all', 'corrected', 'worsened', 'persistent_error', 'persistent_correct')
    strata = pd.MultiIndex.from_tuples(
        [(arm, K, outcome, quartile, n) for arm in ARMS[1:] for K in KS for outcome in contrasts
         for quartile in ('all','1','2','3','4') for n in ('all', *map(str, range(2, K+1)))],
        names=['arm', *GROUP])
    table = pd.concat(tables, ignore_index=True).set_index(strata.names).reindex(strata)
    counts = [c for c in table if c == 'seeds_observed' or c.endswith(('_seeds','_images','_images_in_stratum'))]
    table[counts] = table[counts].fillna(0).astype(int)
    return table.reset_index()


def display(value):
    return '—' if pd.isna(value) else f'{value:.6f}'


def report(table, distribution, audit):
    main = table[(table.n == 'all') & (table.quartile == 'all')]
    text = ['# Multi-Rival Polarity Geometry Audit', '',
            'CUB VAL1198，StageA0，FT0–FT3。D 为 C3T Top-1，M 为 C3T Top-3。K=3 是主分析，K=5、10 是敏感性分析。',
            '', '## 同图像、同概念位置上的 C3T 减 B', '',
            '|K|模型|正确性转移|有效 FT|Δ mean cosine|Δ 负余弦比例|Δ min cosine|Δ worst signed|Δ rho|Δ gap|gap 增/减/平 FT|',
            '|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for row in main.sort_values(['K','arm','outcome']).itertuples():
        metrics = '|'.join(display(getattr(row,m+'_delta_mean')) for m in METRICS)
        text.append(f'|{row.K}|{row.arm}|{row.outcome}|{row.seeds_observed}|{metrics}|'
                    f'{row.gap_positive_seeds}/{row.gap_negative_seeds}/{row.gap_ties_seeds}|')
    text += ['', '## 共享有效位置的分布', '',
             '每个 FT 内汇集配对位置，线性插值计算分位数。表中各 FT 的分位数等权平均。'
             '逐 FT 分位数、各阈值命中数和位置分母见 per_seed_position_distribution.csv。',
             '', '|K|模型|指标|有效 FT|每 FT 位置数范围|P05|P25|P50|P75|P95|',
             '|---:|---|---|---:|---|---:|---:|---:|---:|---:|']
    rate_rows = []
    for (K, arm), block in distribution.groupby(['K','arm'], sort=True):
        means = block.select_dtypes('number').mean()
        used = int(block.positions.gt(0).sum())
        span = f'{block.positions.min()}–{block.positions.max()}'
        for m in VARIABLES:
            values = '|'.join(display(means[f'{m}_p{q:02d}']) for q in LEVELS)
            text.append(f'|{K}|{arm}|{m}|{used}|{span}|{values}|')
        # B's image-weighted absolute rates are shared by the two paired comparisons.
        contrast = 'D' if arm == 'B' else arm
        line = main[(main.K == K) & (main.arm == contrast) & (main.outcome == 'all')].iloc[0]
        suffix = '_B_mean' if arm == 'B' else '_mean'
        values = [*(means[r] for r in RATES), *(line[r+suffix] for r in RATES)]
        rate_rows.append(f'|{K}|{arm}|' + '|'.join(display(v) for v in values) + '|')
    text += ['', '## 描述性阈值比例', '',
             '每列给出 0 到 1 的比例。位置加权列先在每个 FT 内计算总命中数／总有效位置数；'
             '图像等权列先求每张图像的比例，再在有贡献的图像中等权平均。两者均对可用 FT 等权平均。'
             '三个阈值只用于描述分布，机制解释需结合连续几何量、配对差、分层覆盖和跨 FT 一致性。',
             '', '|K|模型|位置 worst≤0|位置 ρ≤0.1|位置 ρ≤0.2|图像 worst≤0|图像 ρ≤0.1|图像 ρ≤0.2|',
             '|---:|---|---:|---:|---:|---:|---:|---:|', *rate_rows, '',
             'cross_seed_summary.csv 按 B→D、B→M、B margin 四分位及有效 rival 数保存各 FT 的图像数、'
             '绝对值、配对差、跨 FT 样本 SD 和差值方向。图像内分位数的均值单列在该 CSV 中。'
             '验证图像在四个 FT 中重复，位置比例和分位数均作为描述量。零分母显示为空。', '',
             '## 数值和权限审计', '',
             f"最大残差为 {audit['residual_max']}。12 个端点的 QP 实际求解次数为 "
             f"{sum(v['solves'] for v in audit['hull_cache'].values())}，缓存命中 "
             f"{sum(v['hits'] for v in audit['hull_cache'].values())} 次。"
             'data_permission_audit.json 给出缓存全文件摘要、数值读取范围和逐 FT/K/模型的排除计数。']
    return '\n'.join(text)+'\n'


def verify_completion(out):
    seal = read(out/'COMPLETE.json')
    require(seal.get('schema') == SCHEMA and set(seal.get('sha256', {})) == set(CORE_FILES),
            'reviewed schema and all core artifacts required')
    for name, digest in seal['sha256'].items():
        require(sha(out/name) == digest, 'changed or incomplete artifact '+name)


def publish(out, table, markdown):
    csv_name, report_name = 'cross_seed_summary.csv', 'GEOMETRY_AUDIT_REPORT.md'
    for name in (csv_name, report_name):
        with NamedTemporaryFile(mode='w', dir=out, prefix=name+'.', suffix='.tmp',
                                encoding='utf-8', newline='', delete=False) as tmp:
            if name == csv_name:
                table.to_csv(tmp, index=False)
            else:
                tmp.write(markdown)
        Path(tmp.name).replace(out/name)
    write(out/'SUMMARY_COMPLETE.json', dict(schema=SCHEMA, sha256={
        name:sha(out/name) for name in ('COMPLETE.json', csv_name, report_name)}))


def summary(out=OUT):
    verify_completion(out)
    config = read(out/'config.json')
    require(config['schema'] == SCHEMA and tuple(config['seeds']) == SEEDS and tuple(config['arms']) == ARMS
            and tuple(config['K']) == KS and len(config['image_ids']) == 1198, 'run configuration')
    df = pd.read_csv(out/'per_image_geometry.csv', dtype={'n':str, 'image':str})
    distribution = pd.read_csv(out/'per_seed_position_distribution.csv')
    validate_tables(df, distribution, config['image_ids'])
    table = summarize_pairs(df)
    markdown = report(table, distribution, read(out/'data_permission_audit.json'))
    publish(out, table, markdown)
    print(out/'GEOMETRY_AUDIT_REPORT.md')


if __name__ == '__main__':
    summary()
