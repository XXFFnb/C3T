"""Independent saved-logit checks for masks, transitions, summaries and original audit tolerances."""
import argparse
import os
from pathlib import Path
import sys
from statistics import mean, stdev
from .common import (ROOT, DEFAULT, METHODS, PAIRS, BUDGETS, STRATA, P0, MAIN, TOP3, LOGIT_ATOL, LOGIT_RTOL, PROB_ATOL,
                     require, read, write, rows, sha, setup, ReadOnlyGuard, input_paths, identities, protocol)


def independent_metrics(y, pred, classes=200):
    """An intentionally separate counting implementation, without core/task_metrics."""
    true = [0] * classes
    predicted = [0] * classes
    correct = [0] * classes
    for a, b in zip(y.tolist(), pred.tolist()):
        true[a] += 1
        predicted[b] += 1
        if a == b:
            correct[a] += 1
    n = len(y)
    if not n:
        return None, None, None
    f1 = [2 * correct[k] / (true[k] + predicted[k]) if true[k] + predicted[k] else 0 for k in range(classes)]
    recall = [correct[k] / true[k] for k in range(classes) if true[k]]
    return 100 * sum(correct) / n, 100 * mean(f1), 100 * mean(recall)


def close(saved, expected, label, tolerance=1e-10):
    if expected is None:
        require(saved in ('', None), 'undefined metric should be NA: ' + label)
    else:
        require(saved not in ('', None) and abs(float(saved) - float(expected)) <= tolerance, 'metric crosscheck: ' + label)


def run(args):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', "launch with CUDA_VISIBLE_DEVICES=''")
    out = setup(args.run_dir)
    guard = ReadOnlyGuard(out, input_paths(identities()))
    sys.addaudithook(guard.hook)
    import numpy as np
    evaluation, summary = read(out / 'EVALUATION_COMPLETE.json'), read(out / 'SUMMARY_COMPLETE.json')
    require(evaluation['status'] == summary['status'] == 'COMPLETE' and evaluation['GPU_used'] is False
            and evaluation['TEST_opened'] is False and summary['GPU_used'] is False, 'CPU-only complete receipts')
    require(read(out / 'PROTOCOL.json') == protocol(), 'exact frozen P1 protocol')
    for seal in [evaluation, summary]:
        for name, digest in seal['artifact_sha256'].items():
            require(sha(out / name) == digest, 'artifact SHA256 ' + name)
    require(summary['evaluation_receipt_sha256'] == sha(out / 'EVALUATION_COMPLETE.json'), 'summary binds evaluation')
    require(all(sha(ROOT / p) == v for p, v in read(out / 'INPUT_SHA256.json').items()), 'sealed source inputs unchanged')
    per, paired = rows(out / 'per_seed.csv'), rows(out / 'paired_per_seed.csv')
    require(len(per) == 3 * 3 * 5 * 4 * 4 and len(paired) == 3 * 3 * 5 * 4 * 4, 'complete method/seed/budget/mask/stratum grids')
    lookup = {(r['partition'], int(r['budget']), r['stratum'], int(r['seed']), r['method']): r for r in per}
    require(len(lookup) == len(per), 'unique per-seed cells')
    require(len({(r['partition'], r['budget'], r['stratum'], r['seed'], r['contrast']) for r in paired}) == len(paired), 'unique paired cells')
    numerical = read(out / 'NUMERICAL_AUDIT.json')
    masks = rows(out / 'VAL_masks.csv')
    require(len(masks) == 1198 and len({r['image_id'] for r in masks}) == 1198, 'mask identity rows')
    for name, expected, excluded in [('VAL1198', 1198, []), ('VAL1197', 1197, ['3310']), ('VAL1196', 1196, ['3310', '10474'])]:
        require(sum(int(r[name]) for r in masks) == expected
                and {r['image_id'] for r in masks if r[name] == '0'} == set(excluded), 'fixed exclusion mask ' + name)
    selections = rows(out / 'fixed_B_selections.csv')
    require(len(selections) == 4 * 1198, 'all fixed B concept selection rows')
    selection_lookup = {(int(r['seed']), r['image_id']): r for r in selections}
    checked = 0
    for seed in range(4):
        with np.load(P0 / f'seed{seed}_B.npz', allow_pickle=False) as z:
            bmask = z['mask'][:1198, 0].copy()
            bq = z['signed_q'][:1198, 0].copy()
            historical_b_logits = z['historical_VAL_logits'].copy()
            ids = z['image_ids'][:1198].astype(str)
            labels = z['labels'][:1198].copy()
            rival = z['rivals'][:1198, 0].copy()
        require(ids.tolist() == [r['image_id'] for r in masks]
                and labels.tolist() == [int(r['class_id']) for r in masks], 'mask full image/label order')
        expected_chosen = []
        for i in range(1198):
            scores = historical_b_logits[i].tolist()
            expected_rival = min((c for c in range(200) if c != int(labels[i])), key=lambda c: (-scores[c], c))
            require(expected_rival == int(rival[i]), 'fixed B rival independent check')
            candidates = [k for k in range(112) if bmask[i, k]]
            chosen = sorted(candidates, key=lambda k: (-abs(bq[i, k]), k))[:5]
            expected_chosen.append(chosen + [-1] * (5 - len(chosen)))
            r = selection_lookup[seed, ids[i]]
            require(int(r['rival_class']) == expected_rival and int(r['candidates']) == len(candidates)
                    and [int(r[f'concept_rank{j+1}']) for j in range(5)] == expected_chosen[-1], 'selection CSV crosscheck')
        expected_chosen = np.array(expected_chosen)
        with np.load(out / f'seed{seed}_B.npz', allow_pickle=False) as z:
            b_correct = z['before_logits'].argmax(1) == labels
        for arm in METHODS:
            key = f'seed{seed}_{arm}'
            with np.load(out / (key + '.npz'), allow_pickle=False) as z:
                d = {k: z[k] for k in z.files}
            require(np.array_equal(d['image_ids'].astype(str), ids) and np.array_equal(d['labels'], labels)
                    and np.array_equal(d['rival'], rival) and np.array_equal(d['candidate_mask'], bmask)
                    and np.array_equal(d['chosen_concepts'], expected_chosen), 'all methods share exactly the same samples and concepts')
            require(d['before_logits'].shape == (1198, 200) and d['after_logits'].shape == (3, 1198, 200)
                    and np.isfinite(d['after_logits']).all(), 'complete finite intervention logits')
            no_candidates = d['candidate_count'] == 0
            require(np.array_equal(d['candidate_count'], bmask.sum(1)), 'candidate count')
            require(np.array_equal(d['after_logits'][:, no_candidates], np.broadcast_to(d['before_logits'][no_candidates], d['after_logits'][:, no_candidates].shape)), 'no-candidate no-op')
            pred0 = d['before_logits'].argmax(1)
            ok = pred0 == labels
            groups = {'all': np.ones(1198, bool), 'model_initial_correct': ok, 'model_initial_wrong': ~ok,
                      'B_initial_correct': b_correct, 'B_initial_wrong': ~b_correct}
            idx = np.arange(1198)
            margin0 = d['before_logits'][idx, labels].astype(np.float64) - d['before_logits'][idx, rival]
            for part in ['VAL1198', 'VAL1197', 'VAL1196']:
                keep = np.array([r[part] == '1' for r in masks])
                require(ids[keep].tolist() == [r['image_id'] for r in masks if r[part] == '1'], 'same mask image order')
                require(len(set(labels[keep].tolist())) == 200, '200 supported classes for each full VAL mask')
                for j, budget in enumerate(BUDGETS):
                    pred1 = d['after_logits'][j].argmax(1)
                    margin1 = d['after_logits'][j, idx, labels].astype(np.float64) - d['after_logits'][j, idx, rival]
                    for group in STRATA:
                        select = keep & groups[group]
                        r = lookup[part, budget, group, seed, arm]
                        n = int(select.sum())
                        pre = independent_metrics(labels[select], pred0[select])
                        post = independent_metrics(labels[select], pred1[select])
                        require(int(r['images']) == n, 'stratum denominator')
                        for k, name in enumerate(['accuracy_percent', 'macro_f1_percent', 'balanced_accuracy_percent']):
                            close(r['pre_' + name], pre[k], 'pre ' + name)
                            close(r['post_' + name], post[k], 'post ' + name)
                        for name, k in [('accuracy_change_pp', 0), ('macro_f1_change_pp', 1), ('balanced_accuracy_change_pp', 2)]:
                            close(r[name], post[k] - pre[k] if n else None, name)
                        corrected = int((select & ~ok & (pred1 == labels)).sum())
                        harmed = int((select & ok & (pred1 != labels)).sum())
                        require(int(r['corrected_count']) == corrected and int(r['harmed_count']) == harmed, 'both transition directions')
                        close(r['accuracy_change_pp'], 100 * (corrected - harmed) / n if n else None, 'transition/accuracy identity')
                        close(r['margin_change_mean'], float((margin1 - margin0)[select].mean()) if n else None, 'fixed rival margin')
                        checked += 1
            audit = numerical[key]
            require(audit['CUDA_initialized'] is False and audit['historical_GPU_replay_exact_claimed'] is False, 'no GPU / false replay claim')
            with np.load(P0 / (key + '.npz'), allow_pickle=False) as z:
                old_cpu = dict(logits=z['logits'][:1198], p=z['p'][:1198])
                old_gpu_logits = z['historical_VAL_logits'].copy()
            historical_file = (TOP3/'evaluation/predictions_and_geometry.npz' if arm == 'M' else MAIN/'evaluation/VAL_predictions.npz')
            with np.load(historical_file, allow_pickle=False) as z:
                old_gpu = dict(logits=z[key+'_logits'], p=z[key+'_p'])
            require(np.array_equal(d['historical_GPU_logits'], old_gpu_logits)
                    and np.array_equal(old_gpu_logits, old_gpu['logits']), 'historical predictions identity')
            error = (d['after_logits'][:, idx, labels].astype(np.float64)-d['after_logits'][:, idx, rival]
                     - margin0[None]-d['analytic_margin_change'])
            close(audit['analytic_margin_shift_max_abs_error'], np.abs(error).max(), 'reported FP32 margin rounding error')
            for kind in ['historical_GPU', 'sealed_P0_CPU']:
                a = audit[kind]
                require(a['logit_atol'] == LOGIT_ATOL and a['logit_rtol'] == LOGIT_RTOL
                        and a['probability_atol'] == PROB_ATOL, 'original tolerances never relaxed')
                old = old_gpu if kind == 'historical_GPU' else old_cpu
                logit_error = np.abs(d['before_logits']-old['logits'])
                prob_error = np.abs(d['probabilities']-old['p'])
                changed = np.flatnonzero(d['before_logits'].argmax(1) != old['logits'].argmax(1))
                close(a['max_abs_logits'], logit_error.max(), 'actual numerical logit error')
                close(a['max_abs_probabilities'], prob_error.max(), 'actual numerical probability error')
                require(a['logit_tolerance_met'] == bool(np.all(logit_error <= LOGIT_ATOL+LOGIT_RTOL*np.abs(old['logits'])))
                        and a['probability_tolerance_met'] == bool(np.all(prob_error <= PROB_ATOL)), 'actual original-tolerance flags')
                require(a['changed_predictions'] == len(changed) and a['changed_image_ids'] == ids[changed].tolist()
                        and a['previous_predictions'] == old['logits'].argmax(1)[changed].tolist()
                        and a['current_predictions'] == pred0[changed].tolist(), 'every device/replay decision mismatch disclosed')
    for r in paired:
        part, budget, group, seed = r['partition'], int(r['budget']), r['stratum'], int(r['seed'])
        a, b = r['contrast'].split('-')
        require((a, b) in PAIRS, 'predefined method contrast')
        require(r['shared_subgroup'] == str(group in ['all', 'B_initial_correct', 'B_initial_wrong']), 'do not claim method-specific strata are same-image comparisons')
        for metric in ['post_accuracy_percent', 'accuracy_change_pp', 'harmed_count', 'margin_change_mean', 'macro_f1_change_pp', 'balanced_accuracy_change_pp']:
            av, bv = lookup[part, budget, group, seed, a][metric], lookup[part, budget, group, seed, b][metric]
            expected = float(av) - float(bv) if av != '' and bv != '' else None
            close(r[metric], expected, 'same-seed pair ' + metric)
    for file, source, group_fields in [('summary.csv', per, ['partition', 'budget', 'stratum', 'method']),
        ('paired_summary.csv', paired, ['partition', 'budget', 'stratum', 'contrast'])]:
        for r in rows(out / file):
            values = [float(x[r['metric']]) for x in source if all(x[k] == r[k] for k in group_fields) and x[r['metric']] != '']
            close(r['mean'], mean(values) if values else None, 'mean ' + file)
            close(r['sample_sd'], stdev(values) if len(values) > 1 else None, 'sample SD ' + file)
            require(int(r['seeds_available']) == len(values) and int(r['positive_seeds']) == sum(v > 0 for v in values)
                    and int(r['negative_seeds']) == sum(v < 0 for v in values), 'seed denominator and signs')
    report = (out / 'CUB_CONCEPT_INTERVENTION_REPORT.md').read_text(encoding='utf-8')
    for token in ['VAL1198', 'VAL1197', 'VAL1196', 'proxy-based oracle', 'NUMERICAL_AUDIT.json', '历史 TEST']:
        require(token in report, 'report disclosure ' + token)
    require(all(sha(ROOT / p) == v for p, v in read(out / 'INPUT_SHA256.json').items()), 'P0/checkpoint/evidence hashes unchanged at end')
    write(out / 'VALIDATION.json', dict(status='PASS', independent_saved_logit_cells_checked=checked,
        masks_and_shared_concepts_checked=True, all_seed_pairs_checked=True, sample_SD_independently_checked=True,
        original_numeric_tolerances_unchanged=True, inputs_unchanged=True, GPU_used=False, TEST_opened=False,
        summary_receipt_sha256=sha(out / 'SUMMARY_COMPLETE.json')))
    print('PASS: independent logits, all masks, concept/rival identity, correct/harm transitions, paired deltas, sample SD, seals; no GPU/TEST')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=DEFAULT)
    run(p.parse_args())


if __name__ == '__main__':
    main()
