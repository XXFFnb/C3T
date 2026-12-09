"""Report E3 beside immutable B/C/E1/E2 FT0 fixed-VAL controls."""
import argparse
from pathlib import Path

from ..common import PACKAGE, read_json, require, sha


METRICS = ('Overall Accuracy', 'Task Macro-F1', 'Balanced Accuracy',
           'Concept Accuracy', 'Concept Macro-F1')


def checked_evaluation(run, expected_status, result_hash_key='results_sha256'):
    result = read_json(run/'evaluation/RESULTS.json')
    complete = read_json(run/'evaluation/COMPLETE.json')
    require(result.get('status', expected_status) == expected_status
            and complete['status'] == expected_status
            and sha(run/'evaluation/RESULTS.json') == complete[result_hash_key],
            'fixed-final evaluation receipt/hash is invalid: '+str(run))
    return result


def row_for(result, candidate=None, seed=0, arm=None):
    if candidate is not None:
        rows = [row for row in result['per_candidate']
                if row['candidate'] == candidate and int(row['seed']) == seed]
    else:
        rows = [row for row in result['per_seed']
                if row['arm'] == arm and int(row['seed']) == seed]
    require(len(rows) == 1, 'expected exactly one result row for a named FT0 control')
    return rows[0]


def fmt(value):
    return f'{float(value):.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=PACKAGE/'runs/awa2_c3t_e3_ft0')
    parser.add_argument('--baseline-run', type=Path,
                        default=PACKAGE/'runs/full_experiment_v14')
    parser.add_argument('--improvements-run', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_improvements_ft0')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    baseline = args.baseline_run.resolve()
    improvements = args.improvements_run.resolve()
    e3 = checked_evaluation(run, 'COMPLETE_E3_FIXED_FINAL_VAL')
    old = checked_evaluation(baseline, 'COMPLETE_ALL16_FIXED_FINAL_VAL',
                             result_hash_key='RESULTS_sha256')
    prior = checked_evaluation(improvements,
                               'COMPLETE_THREE_FT0_CANDIDATES_FIXED_FINAL_VAL')

    e3_complete = read_json(run/'evaluation/COMPLETE.json')
    baseline_complete = read_json(baseline/'evaluation/COMPLETE.json')
    prior_complete = read_json(improvements/'evaluation/COMPLETE.json')
    require(sha(run/'evaluation/IDENTITY.json') == e3_complete['seal_sha256']
            and sha(baseline/'evaluation/IDENTITY.json') ==
            baseline_complete['final_models_seal_sha256']
            and sha(improvements/'evaluation/IDENTITY.json') == prior_complete['seal_sha256'],
            'comparison-control evaluation seals are invalid')
    e3_seal = read_json(run/'evaluation/IDENTITY.json')
    prior_seal = read_json(improvements/'evaluation/IDENTITY.json')
    baseline_seal = read_json(baseline/'evaluation/IDENTITY.json')
    e3_training = read_json(run/'finetune_seed0/E3/IDENTITY.json')
    prior_e1 = next(item for item in prior_seal['models']
                    if item['candidate'] == 'E1')['receipt']['identity']
    baseline_b = next(item for item in baseline_seal['models']
                      if item['arm'] == 'B' and item['seed'] == 0)['receipt']['identity']
    require(e3_seal['selected_StageA_sha256'] == prior_seal['selected_StageA_sha256']
            == baseline_b['StageA100_sha256']
            and e3_training['input_sha256'] == prior_seal['input_sha256']
            and e3_training['cache_sha256'] == prior_e1['cache_sha256']
            and e3_training['source'] == prior_e1['source'],
            'E3 does not share StageA/data/cache/source identity with its controls')
    require(old['concept_note'] ==
            'class-level attribute proxy, NOT image-level faithfulness',
            'baseline concept metric definition differs')

    controls = [
        ('B', row_for(old, arm='B')),
        ('C', row_for(old, arm='C')),
        ('E1: +0.10 BCE +0.10 C3T', row_for(prior, candidate='E1')),
        ('E2: +0.05 C3T', row_for(prior, candidate='E2_L005')),
        ('E2: +0.025 C3T', row_for(prior, candidate='E2_L0025')),
    ]
    e3_row = row_for(e3, candidate='E3')
    all_rows = controls + [('E3: +0.10 BCE +0.025 C3T', e3_row)]

    lines = [
        '# AwA2 C3T E3 FT0 Results', '',
        'E3 is a development-seed experiment. It uses the fixed epoch-20 checkpoint and one fixed VAL evaluation. The result is exploratory and does not establish independent generalization; FT1-FT3 were not run.', '',
        '| Method | Overall Accuracy (%) | Task Macro-F1 (%) | Balanced Accuracy (%) | Concept Accuracy (%) | Concept Macro-F1 (%) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, result in all_rows:
        lines.append('| '+name+' | '+' | '.join(fmt(result[key]) for key in METRICS)+' |')

    lines.extend(['', '## E3 deltas', '',
        'Each cell is E3 minus the named FT0 control, in percentage points. Negative values are retained.', '',
        '| Comparison | Overall Accuracy | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |',
        '|---|---:|---:|---:|---:|---:|'])
    for name, control in controls:
        deltas = [float(e3_row[key])-float(control[key]) for key in METRICS]
        lines.append('| E3 - '+name+' | '+' | '.join(f'{value:+.4f}' for value in deltas)+' |')

    b = controls[0][1]
    c = controls[1][1]
    lines.extend(['', '## Predeclared review points', '',
        f"- Task Accuracy > B: **{float(e3_row['Overall Accuracy']) > float(b['Overall Accuracy'])}** ({fmt(e3_row['Overall Accuracy'])}% vs {fmt(b['Overall Accuracy'])}%).",
        f"- Concept Accuracy >= B: **{float(e3_row['Concept Accuracy']) >= float(b['Concept Accuracy'])}** ({fmt(e3_row['Concept Accuracy'])}% vs {fmt(b['Concept Accuracy'])}%).",
        f"- Task Accuracy vs C: {float(e3_row['Overall Accuracy'])-float(c['Overall Accuracy']):+.4f} percentage points; Concept Accuracy vs C: {float(e3_row['Concept Accuracy'])-float(c['Concept Accuracy']):+.4f} percentage points.",
        f"- Task Macro-F1 vs B: {float(e3_row['Task Macro-F1'])-float(b['Task Macro-F1']):+.4f} points; Balanced Accuracy vs B: {float(e3_row['Balanced Accuracy'])-float(b['Balanced Accuracy']):+.4f} points.",
        '- These are single-seed descriptive differences. No statistical significance or seed stability is inferred.', '',
        '## Training loss and gradient diagnostics', '',
        '| Quantity | E3 value |', '|---|---:|'])

    receipt = read_json(run/'finetune_seed0/E3/TRAINING_COMPLETE.json')
    import csv
    import json
    audits = []
    with (run/'finetune_seed0/E3/diagnostics.csv').open(
            newline='', encoding='utf-8') as stream:
        for record in csv.DictReader(stream):
            extra = json.loads(record['extra'])
            if extra.get('component_gradient_audit') is not None:
                audits.append(extra['component_gradient_audit'])
    require(audits, 'E3 component-gradient audit records are missing')
    components = [item['weighted_component_norms'] for item in audits]
    cosines = [item['weighted_C3T_vs_weighted_BCE_cosine'] for item in audits
               if item['weighted_C3T_vs_weighted_BCE_cosine'] is not None]
    require(cosines, 'E3 BCE-C3T gradient cosine records are missing')
    mean = lambda values: sum(values)/len(values)
    diagnostics = [
        ('CE gradient norm', mean([item['CE'] for item in components])),
        ('Weighted KL gradient norm', mean([item['weighted_KL'] for item in components])),
        ('Combined weighted BCE gradient norm', mean([
            item['combined_weighted_BCE_norm'] for item in audits])),
        ('Weighted Top-3 C3T gradient norm', mean([item['weighted_C3T'] for item in components])),
        ('BCE-C3T gradient cosine', mean(cosines)),
        ('Valid Top-3 triples across 20 epochs', receipt['valid_triples']),
        ('Unique supervised slots / legal TRAIN-L slots',
         f"{receipt['unique_supervised_slots']} / {receipt['legal_L_slots']}"),
    ]
    for label, value in diagnostics:
        lines.append(f'| {label} | {value:.6g} |' if isinstance(value, float)
                     else f'| {label} | {value} |')

    curves = read_json(run/'finetune_seed0/E3/epoch_curves.json')
    terms = curves[-1]['terms']
    lines.extend(['', 'Epoch-20 terms are the logged per-batch means with the fixed weights applied.', '',
        '| Contribution | Epoch-20 value |', '|---|---:|',
        f'| CE | {terms[1]:.6g} |', f'| 0.05 x KL | {0.05*terms[2]:.6g} |',
        f'| 0.10 x base BCE_L | {0.10*terms[3]:.6g} |',
        f'| 0.10 x extra BCE_L | {0.10*terms[4]:.6g} |',
        f'| 0.025 x Top-3 C3T | {0.025*terms[5]:.6g} |', '',
        '## Protocol and provenance', '',
        'E3 objective: `L_B + 0.10 * BCE_L + 0.025 * L_C3T`, where `L_B = CE + 0.05 * KL + 0.10 * BCE_L`; C3T uses the original Top-3 rival selection, TRAIN-L polarity mask, and mean over valid TRAIN-L triples. Both BCE terms use the same authorized TRAIN-L concept labels. Initialization, data split, architecture, Adam groups, FP32 precision, FT0 seed, 20 epochs, 9,320 updates, 595,460 image exposures, and the 0.5 concept threshold match the existing experiment.', '',
        'No VAL/TEST label participates in training. VAL is read only after the single predeclared E3 final checkpoint is sealed; no epoch or candidate is selected by VAL. TEST remains closed. Concept targets are TRAIN-L-derived class-level attribute proxies, not image-level concept truth.', '',
        f'- E3 fixed-final metrics: `{run}/evaluation/RESULTS.json`',
        f'- E3 training diagnostics: `{run}/finetune_seed0/E3/diagnostics.csv`',
        f'- Existing E1/E2 controls: `{improvements}/evaluation/RESULTS.json`',
        f'- Existing B/C controls: `{baseline}/evaluation/RESULTS.json`',
    ])
    destination = run/'AWA2_C3T_E3_RESULTS.md'
    content = '\n'.join(lines)+'\n'
    if destination.exists():
        require(destination.read_text(encoding='utf-8') == content,
                'existing E3 summary differs; preserve and review')
    else:
        destination.write_text(content, encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
