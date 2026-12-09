"""Create an FT0 exploratory report beside immutable original results."""
import argparse
import csv
import json
from pathlib import Path

from ..common import PACKAGE, read_json, require, sha


METRICS = ('Overall Accuracy', 'Task Macro-F1', 'Balanced Accuracy',
           'Concept Accuracy', 'Concept Macro-F1')


def percent(value):
    return f'{value:.4f}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path,
                        default=PACKAGE/'runs/awa2_c3t_improvements_ft0')
    parser.add_argument('--baseline-run', type=Path,
                        default=PACKAGE/'runs/full_experiment_v14')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    baseline = args.baseline_run.resolve()
    result = read_json(run/'evaluation/RESULTS.json')
    complete = read_json(run/'evaluation/COMPLETE.json')
    require(result['status'] == 'COMPLETE_THREE_FT0_CANDIDATES_FIXED_FINAL_VAL'
            and complete['status'] == result['status']
            and complete['results_sha256'] is not None
            and sha(run/'evaluation/RESULTS.json') == complete['results_sha256']
            and sha(run/'evaluation/IDENTITY.json') == complete['seal_sha256'],
            'fixed final evaluation is not complete')
    old = read_json(baseline/'evaluation/RESULTS.json')
    old_complete = read_json(baseline/'evaluation/COMPLETE.json')
    require(old_complete['status'] == 'COMPLETE_ALL16_FIXED_FINAL_VAL'
            and sha(baseline/'evaluation/RESULTS.json') == old_complete['RESULTS_sha256']
            and old['concept_note'] == 'class-level attribute proxy, NOT image-level faithfulness',
            'original four-seed baseline result/seal is missing')
    baseline_rows = {(int(row['seed']), row['arm']): row for row in old['per_seed']}
    require(all((0, arm) in baseline_rows for arm in 'BCD'), 'original FT0 controls are incomplete')
    candidate_rows = {row['candidate']: row for row in result['per_candidate']}
    require(set(candidate_rows) == {'E1', 'E2_L005', 'E2_L0025'},
            'all three predeclared candidate results are required')

    rows = [('B', baseline_rows[(0, 'B')]), ('C', baseline_rows[(0, 'C')]),
            ('Top-3', baseline_rows[(0, 'M')]),
            ('E1', candidate_rows['E1']),
            ('E2 lambda=0.05', candidate_rows['E2_L005']),
            ('E2 lambda=0.025', candidate_rows['E2_L0025'])]
    lines = [
        '# AwA2 C3T Improvement Results', '',
        'All new rows are FT0 development-seed results. They are exploratory and are not independent generalization evidence. Original B/C/Top-3 values are read-only controls from the completed four-seed run.', '',
        '| Method | Overall Accuracy (%) | Task Macro-F1 (%) | Balanced Accuracy (%) | Concept Accuracy (%) | Concept Macro-F1 (%) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, row in rows:
        lines.append('| '+name+' | '+' | '.join(percent(float(row[metric])) for metric in METRICS)+' |')

    lines.extend(['', '## TRAIN supervision and gradient diagnostics', '',
        '| Candidate | Valid C3T triples | Unique slots / legal slots | Mean CE grad norm | Mean weighted KL grad norm | Mean combined weighted BCE grad norm | Mean weighted C3T grad norm | Mean BCE-C3T cosine |',
        '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for candidate in ('E1', 'E2_L005', 'E2_L0025'):
        receipt = read_json(run/'finetune_seed0'/candidate/'TRAINING_COMPLETE.json')
        audits = []
        with (run/'finetune_seed0'/candidate/'diagnostics.csv').open(
                newline='', encoding='utf-8') as stream:
            for record in csv.DictReader(stream):
                extra = json.loads(record['extra'])
                audit = extra.get('component_gradient_audit')
                if audit is not None:
                    audits.append(audit)
        require(audits, f'missing component-gradient audit for {candidate}')
        bce_norms = [item['combined_weighted_BCE_norm'] for item in audits]
        component = [item['weighted_component_norms'] for item in audits]
        ce_norms = [item['CE'] for item in component]
        kl_norms = [item['weighted_KL'] for item in component]
        c3t_norms = [item['weighted_C3T'] for item in component]
        cosines = [item['weighted_C3T_vs_weighted_BCE_cosine'] for item in audits
                   if item['weighted_C3T_vs_weighted_BCE_cosine'] is not None]
        mean = lambda values: sum(values)/len(values) if values else float('nan')
        coverage = (receipt['unique_supervised_slots'], receipt['legal_L_slots'])
        lines.append(f"| {candidate} | {receipt['valid_triples']} | {coverage[0]} / {coverage[1]} | "
                     f"{mean(ce_norms):.6g} | {mean(kl_norms):.6g} | "
                     f"{mean(bce_norms):.6g} | {mean(c3t_norms):.6g} | "
                     f"{mean(cosines):.6g} |")

    lines.extend(['', 'The epoch-20 scalar values below are exact means of the per-batch loss terms recorded across that epoch, with the fixed objective weights applied.', '',
        '| Candidate | CE | 0.05 x KL | 0.10 x base BCE | extra BCE contribution | C3T contribution |',
        '|---|---:|---:|---:|---:|---:|'])
    for candidate in ('E1', 'E2_L005', 'E2_L0025'):
        receipt = read_json(run/'finetune_seed0'/candidate/'TRAINING_COMPLETE.json')
        curves = read_json(run/'finetune_seed0'/candidate/'epoch_curves.json')
        final_terms = curves[-1]['terms']
        objective = receipt['identity']['objective']
        weighted = (final_terms[1], 0.05*final_terms[2], 0.10*final_terms[3],
                    objective['extra_BCE_weight']*final_terms[4],
                    objective['C3T_weight']*final_terms[5])
        lines.append('| '+candidate+' | '+' | '.join(f'{value:.6g}' for value in weighted)+' |')

    lines.extend(['', '## Candidate definitions', '',
        '- E1: `L_B + 0.10 * BCE_L + 0.10 * L_C3T`, with Top-3 C3T.',
        '- E2 lambda=0.05: `L_B + 0.05 * L_C3T`, with the original Top-3 construction.',
        '- E2 lambda=0.025: `L_B + 0.025 * L_C3T`, with the original Top-3 construction.',
        '', '## Protocol', '',
        'Every candidate uses the same StageA100 checkpoint, TRAIN split and TRAIN-L-derived class attribute proxy as the original AwA2 v2 run. Each uses FT0 seed 0, 20 epochs, 9,320 updates, and the fixed epoch-20 checkpoint. VAL concept predictions use threshold 0.5. No epoch or candidate was selected using VAL, and TEST was not opened.', '',
        'Gradient norms and cosines are averaged over the eligible sparse TRAIN audit updates: every 100-update diagnostic boundary where the batch contains authorized TRAIN-L rows and at least one valid C3T triple. Negative cosine indicates opposing directions on the audited update; the average is descriptive and does not by itself prove why the fixed-VAL metrics changed.', '',
        'A single FT0 result does not provide a seed mean or standard deviation. Review all five metrics together; do not treat a numerical gain on this development seed as confirmatory. FT1-FT3 require a separate owner decision.', '',
        '## Provenance', '',
        f'- New fixed-final metrics: `{run}/evaluation/RESULTS.json`',
        f'- New evaluation seal: `{run}/evaluation/IDENTITY.json`',
        f'- Existing controls: `{baseline}/evaluation/RESULTS.json`',
        f'- Per-candidate loss/gradient logs: `{run}/finetune_seed0/<candidate>/diagnostics.csv`',
    ])
    destination = run/'AWA2_C3T_IMPROVEMENT_RESULTS.md'
    data = '\n'.join(lines)+'\n'
    if destination.exists():
        require(destination.read_text(encoding='utf-8') == data,
                'existing summary differs; preserve and review')
    else:
        destination.write_text(data, encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
