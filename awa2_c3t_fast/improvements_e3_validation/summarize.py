"""Combine frozen E3 FT0-FT3 metrics with the unchanged v14 B/C controls."""
import argparse
import math
from pathlib import Path

from ..common import PACKAGE, read_json, require, sha


METRICS = ('Overall Accuracy', 'Task Macro-F1', 'Balanced Accuracy',
           'Concept Accuracy', 'Concept Macro-F1')
SEEDS = (0, 1, 2, 3)
DEFAULT_RUN = PACKAGE/'runs/awa2_c3t_e3_ft1_ft3'


def sample_stats(values):
    require(len(values) >= 2, 'sample SD requires at least two seed values')
    mean = sum(values)/len(values)
    variance = sum((value-mean)**2 for value in values)/(len(values)-1)
    return mean, math.sqrt(variance)


def evaluation(run, status, result_hash_key='results_sha256'):
    result = read_json(run/'evaluation/RESULTS.json')
    complete = read_json(run/'evaluation/COMPLETE.json')
    require(result.get('status', status) == status
            and complete['status'] == status
            and sha(run/'evaluation/RESULTS.json') == complete[result_hash_key],
            f'fixed-final evaluation receipt/hash mismatch: {run}')
    return result, complete


def metric_rows(result, *, arm=None, candidate=None, seeds=SEEDS):
    if arm is not None:
        rows = [row for row in result['per_seed']
                if row['arm'] == arm and int(row['seed']) in seeds]
    else:
        rows = [row for row in result['per_candidate']
                if row['candidate'] == candidate and int(row['seed']) in seeds]
    keyed = {int(row['seed']): row for row in rows}
    require(len(rows) == len(seeds) and set(keyed) == set(seeds),
            f'incomplete per-seed metric rows for {arm or candidate}')
    for row in keyed.values():
        require(all(math.isfinite(float(row[key])) for key in METRICS),
                'nonfinite fixed-final metric')
    return keyed


def fmt(value):
    return f'{float(value):.4f}'


def fmt_stats(values):
    mean, sd = sample_stats([float(value) for value in values])
    return f'{mean:.4f} ± {sd:.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--e3-ft0-run', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_e3_ft0')
    parser.add_argument('--baseline-run', type=Path,
                        default=PACKAGE/'runs/full_experiment_v14')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    e3_ft0 = args.e3_ft0_run.resolve()
    baseline = args.baseline_run.resolve()

    old, old_complete = evaluation(baseline, 'COMPLETE_ALL16_FIXED_FINAL_VAL',
                                   result_hash_key='RESULTS_sha256')
    e3_zero, e3_zero_complete = evaluation(e3_ft0,
                                            'COMPLETE_E3_FIXED_FINAL_VAL')
    e3_independent, e3_independent_complete = evaluation(
        run, 'COMPLETE_E3_FT1_FT3_FIXED_FINAL_VAL')
    require(old['concept_note'] ==
            'class-level attribute proxy, NOT image-level faithfulness',
            'baseline concept metric definition differs')
    require(e3_zero['concept_labels'] == e3_independent['concept_labels']
            == 'TRAIN-L-derived class-level attribute proxy'
            and e3_zero['concept_threshold'] ==
                e3_independent['concept_threshold'] == 0.5
            and e3_zero['TEST_opened'] is False
            and e3_independent['TEST_opened'] is False,
            'E3 metric definitions/threshold/access protocol changed')

    old_identity = read_json(baseline/'evaluation/IDENTITY.json')
    e3_zero_identity = read_json(e3_ft0/'evaluation/IDENTITY.json')
    e3_independent_identity = read_json(run/'evaluation/IDENTITY.json')
    require(sha(baseline/'evaluation/IDENTITY.json') ==
                old_complete['final_models_seal_sha256']
            and sha(e3_ft0/'evaluation/IDENTITY.json') ==
                e3_zero_complete['seal_sha256']
            and sha(run/'evaluation/IDENTITY.json') ==
                e3_independent_complete['seal_sha256'],
            'evaluation seal/checkpoint set changed')

    e3_zero_training = read_json(
        e3_ft0/'finetune_seed0/E3/TRAINING_COMPLETE.json')
    require(e3_zero_identity['selected_StageA_sha256']
            == e3_independent_identity['selected_StageA_sha256']
            == e3_zero_training['identity']['StageA100_sha256'],
            'E3 seed groups do not share the same StageA checkpoint')
    require(e3_zero_training['identity']['input_sha256']
            == e3_independent_identity['input_sha256'],
            'E3 seed groups use different training inputs')

    baseline_b_identity = next(item['receipt']['identity']
        for item in old_identity['models']
        if item['seed'] == 0 and item['arm'] == 'B')
    baseline_c_identity = next(item['receipt']['identity']
        for item in old_identity['models']
        if item['seed'] == 0 and item['arm'] == 'C')
    e3_training = {}
    for seed in (1, 2, 3):
        e3_training[seed] = read_json(
            run/f'finetune_seed{seed}/E3/TRAINING_COMPLETE.json')
        identity = e3_training[seed]['identity']
        require(identity['StageA100_sha256'] ==
                    e3_zero_training['identity']['StageA100_sha256']
                and identity['input_sha256'] ==
                    e3_zero_training['identity']['input_sha256']
                and identity['cache_sha256'] ==
                    e3_zero_training['identity']['cache_sha256']
                and identity['source'] == e3_zero_training['identity']['source']
                and identity['objective']['extra_BCE_weight'] == 0.10
                and identity['objective']['C3T_weight'] == 0.025,
                f'FT{seed} E3 training provenance/objective changed')
    require(e3_zero_training['identity']['source'] == baseline_b_identity['source']
            == baseline_c_identity['source']
            and e3_zero_training['identity']['cache_sha256'] ==
                baseline_b_identity['cache_sha256']
            == baseline_c_identity['cache_sha256'],
            'B/C/E3 source or feature-cache identity differs')

    b_rows = metric_rows(old, arm='B')
    c_rows = metric_rows(old, arm='C')
    e3_rows = {0: metric_rows(e3_zero, candidate='E3', seeds=(0,))[0]}
    e3_rows.update(metric_rows(e3_independent, arm='E3', seeds=(1, 2, 3)))
    require(set(e3_rows) == set(SEEDS), 'E3 FT0-FT3 metrics are incomplete')

    lines = [
        '# AwA2 E3 FT0-FT3 Validation', '',
        'E3 was frozen after FT0 development. FT1-FT3 are the independent seed validation; no E3 weights or hyperparameters were changed. All values are fixed epoch-20 VAL metrics, with concept threshold 0.5. The concept targets are TRAIN-L-derived class-level attribute proxies, not image-level ground truth. TEST was not opened.', '',
        '| Seed | Role | Method | Overall Accuracy (%) | Task Macro-F1 (%) | Balanced Accuracy (%) | Concept Accuracy (%) | Concept Macro-F1 (%) |',
        '|---:|---|---|---:|---:|---:|---:|---:|',
    ]
    for seed in SEEDS:
        role = 'Development' if seed == 0 else 'Independent validation'
        for method, table in (('B', b_rows), ('C', c_rows), ('E3', e3_rows)):
            row = table[seed]
            lines.append('| '+str(seed)+' | '+role+' | '+method+' | '
                +' | '.join(fmt(row[key]) for key in METRICS)+' |')

    lines.extend(['', '## Four-seed Mean ± Sample SD', '',
        '| Method | Overall Accuracy (%) | Task Macro-F1 (%) | Balanced Accuracy (%) | Concept Accuracy (%) | Concept Macro-F1 (%) |',
        '|---|---:|---:|---:|---:|---:|'])
    for method, table in (('B', b_rows), ('C', c_rows), ('E3', e3_rows)):
        lines.append('| '+method+' | '+' | '.join(
            fmt_stats([table[seed][key] for seed in SEEDS]) for key in METRICS)+' |')

    lines.extend(['', '## Paired E3 Differences', '',
        'Each value is E3 minus the same seed of B or C, in percentage points.', '',
        '| Seed | Comparison | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |',
        '|---:|---|---:|---:|---:|---:|---:|'])
    paired = {'E3-B': {}, 'E3-C': {}}
    for seed in SEEDS:
        for comparison, control in (('E3-B', b_rows), ('E3-C', c_rows)):
            deltas = {key: float(e3_rows[seed][key])-float(control[seed][key])
                      for key in METRICS}
            paired[comparison][seed] = deltas
            lines.append('| '+str(seed)+' | '+comparison+' | '
                +' | '.join(f'{deltas[key]:+.4f}' for key in METRICS)+' |')

    lines.extend(['', '### Paired Difference Mean ± Sample SD', '',
        '| Comparison | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |',
        '|---|---:|---:|---:|---:|---:|'])
    for comparison in ('E3-B', 'E3-C'):
        lines.append('| '+comparison+' | '+' | '.join(
            fmt_stats([paired[comparison][seed][key] for seed in SEEDS])
            for key in METRICS)+' |')

    lines.extend(['', '## Independent Seeds FT1-FT3', '',
        '| Method | Overall Accuracy (%) | Task Macro-F1 (%) | Balanced Accuracy (%) | Concept Accuracy (%) | Concept Macro-F1 (%) |',
        '|---|---:|---:|---:|---:|---:|'])
    independent = (1, 2, 3)
    for method, table in (('B', b_rows), ('C', c_rows), ('E3', e3_rows)):
        lines.append('| '+method+' | '+' | '.join(
            fmt_stats([table[seed][key] for seed in independent])
            for key in METRICS)+' |')
    for comparison, control in (('E3-B', b_rows), ('E3-C', c_rows)):
        deltas = {key: [float(e3_rows[seed][key])-float(control[seed][key])
                        for seed in independent] for key in METRICS}
        lines.append('| '+comparison+' paired delta | '+' | '.join(
            fmt_stats(deltas[key]) for key in METRICS)+' |')

    independent_b = {key: sum(float(b_rows[seed][key]) for seed in independent)/3
                      for key in METRICS}
    independent_c = {key: sum(float(c_rows[seed][key]) for seed in independent)/3
                      for key in METRICS}
    independent_e3 = {key: sum(float(e3_rows[seed][key]) for seed in independent)/3
                      for key in METRICS}
    task_above_b = independent_e3['Overall Accuracy'] > independent_b['Overall Accuracy']
    concept_at_least_b = independent_e3['Concept Accuracy'] >= independent_b['Concept Accuracy']
    lines.extend(['', '## Frozen Review Criteria', '',
        f"- FT1-FT3 mean Task Accuracy > B: **{task_above_b}**; paired mean difference {independent_e3['Overall Accuracy']-independent_b['Overall Accuracy']:+.4f} points.",
        f"- FT1-FT3 mean Concept Accuracy >= B: **{concept_at_least_b}**; paired mean difference {independent_e3['Concept Accuracy']-independent_b['Concept Accuracy']:+.4f} points.",
        f"- FT1-FT3 Task Macro-F1 difference vs B: {independent_e3['Task Macro-F1']-independent_b['Task Macro-F1']:+.4f} points.",
        f"- FT1-FT3 Balanced Accuracy difference vs B: {independent_e3['Balanced Accuracy']-independent_b['Balanced Accuracy']:+.4f} points.",
        f"- FT1-FT3 Task Accuracy difference vs C: {independent_e3['Overall Accuracy']-independent_c['Overall Accuracy']:+.4f} points; Concept Accuracy difference vs C: {independent_e3['Concept Accuracy']-independent_c['Concept Accuracy']:+.4f} points.",
        '- Negative changes are reported as observed. The three independent seeds are descriptive; no claim of statistical significance is made.', '',
        '## Protocol and Provenance', '',
        'E3 remained `L_B + 0.10 * BCE_L + 0.025 * L_C3T`, with the original Top-3 rival selection and valid-triple mean normalization. Each seed starts from the same StageA100 checkpoint with its own matching seed initialization and FT schedule. The data split, TRAIN-L-only concept supervision, architecture, Adam groups, augmentation, FP32/no AMP/no TF32, 20 epochs, 9,320 updates, 595,460 image exposures, epoch-20 selection, and 0.5 concept threshold are fixed. B and C are read-only controls from the existing v14 run.', '',
        'FT0 is the development seed used for the initial E3 decision. FT1-FT3 were not used to tune the method or select a checkpoint. VAL was evaluated once after the corresponding final checkpoints were sealed; TEST remained closed.', '',
        f'- Original B/C metrics and seal: `{baseline}/evaluation/RESULTS.json` and `{baseline}/evaluation/IDENTITY.json`',
        f'- E3 FT0 metrics and seal: `{e3_ft0}/evaluation/RESULTS.json` and `{e3_ft0}/evaluation/IDENTITY.json`',
        f'- E3 FT1-FT3 metrics and seal: `{run}/evaluation/RESULTS.json` and `{run}/evaluation/IDENTITY.json`',
        f'- E3 FT1-FT3 gradient/loss logs: `{run}/finetune_seed*/E3/diagnostics.csv`',
    ])

    destination = run/'AWA2_C3T_E3_FOUR_SEED_VALIDATION.md'
    content = '\n'.join(lines)+'\n'
    if destination.exists():
        require(destination.read_text(encoding='utf-8') == content,
                'existing four-seed report differs; preserve and review')
    else:
        destination.write_text(content, encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
