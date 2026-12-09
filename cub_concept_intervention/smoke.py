"""Bounded CPU checks; synthetic results stay under smoke and are not scientific results."""
import argparse
import ast
import os
from pathlib import Path
import sys
import time

from .common import (ROOT, PACKAGE, DEFAULT, METHODS, BUDGETS, STRATA, require, sha,
                     read, write, setup, identities, input_paths, ReadOnlyGuard)


def synthetic_checks(out):
    import numpy as np
    import torch
    from .core import selections, selector, intervene, metric_row, task_metrics, aggregate_endpoint
    from .summarize import summarize, pair_rows, report_text, latex_text, figures
    from .validate import independent_metrics

    # Ties resolve by concept ID; invalid high scores cannot enter the ranking.
    valid = np.array([[1, 1, 0, 1, 1, 1], [0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 1, 0]], bool)
    score = np.array([[2., -2., 999., 4., -1., 3.], [1., 2., 3., 4., 5., 6.], [1., 2., 3., 4., 8., 6.]])
    chosen, count = selections(valid, score)
    require(chosen.tolist() == [[3, 5, 0, 1, 4], [-1]*5, [4, 1, -1, -1, -1]]
            and count.tolist() == [5, 0, 2], 'ranking/ties/zero/fewer candidates')
    require(selector(chosen, 3, 6).sum(1).tolist() == [3, 0, 2], 'actual intervention counts')
    torch.manual_seed(1907)
    p = torch.rand(3, 6, dtype=torch.float64)
    ep, en = torch.randn(3, 6, 2, dtype=torch.float64), torch.randn(3, 6, 2, dtype=torch.float64)
    w, bias = torch.randn(4, 12, dtype=torch.float64), torch.randn(4, dtype=torch.float64)
    targets = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 1, 0, 0, 1], [1, 1, 0, 0, 0, 1]])
    saved = [v.clone() for v in [p, ep, en, w, bias]]
    before = torch.nn.functional.linear((ep*p[:, :, None] + en*(1-p[:, :, None])).flatten(1), w, bias)
    after = intervene(p, ep, en, w, bias, targets, chosen)
    for j, budget in enumerate(BUDGETS):
        independent = p.clone()
        for i in range(3):
            for k in chosen[i, :budget]:
                if k >= 0:
                    independent[i, k] = float(targets[i, k])
        # Independent class/concept sum rather than the intervention's flattened linear call.
        context = ep*independent[:, :, None] + en*(1-independent[:, :, None])
        expected = (context[:, None]*w.reshape(1, 4, 6, 2)).sum((2, 3)) + bias
        require(torch.allclose(after[j], expected, atol=2e-14, rtol=2e-14), 'native mixture matches independent head sum')
        direction = w.reshape(4, 6, 2)[0] - w.reshape(4, 6, 2)[1]
        q = (direction[None]*(ep-en)).sum(-1)
        analytic = ((independent-p)*q).sum(1)
        actual = after[j, :, 0]-after[j, :, 1]-before[:, 0]+before[:, 1]
        require(torch.allclose(actual, analytic, atol=2e-14, rtol=2e-14), 'analytic fixed-rival margin identity')
        require(torch.equal(after[j, 1], before[1]), 'no-candidate image remains a no-op')
    require(all(torch.equal(a, b) for a, b in zip(saved, [p, ep, en, w, bias])), 'no input or parameter mutation')
    # Fixed-rival margin improvement need not improve multiclass classification.
    initial, changed = np.array([[2., 1., 0.]]), np.array([[2., 0., 3.]])
    require(initial.argmax(1)[0] == 0 and changed.argmax(1)[0] == 2
            and changed[0, 0]-changed[0, 1] > initial[0, 0]-initial[0, 1], 'other rival may introduce an error')
    y = np.array([0, 0, 1, 1])
    before_logits = np.array([[4, 1, 0], [0, 3, 1], [0, 5, 1], [0, 3, 2]], dtype=np.float32)
    after_logits = np.array([[0, 5, 1], [3, 0, 1], [1, 2, 5], [0, 3, 1]], dtype=np.float32)
    t = metric_row(y, before_logits, after_logits, np.array([1, 1, 0, 0]), np.ones(4, bool),
                   np.array([1, 0, 3, 2]), 3, np.ones((4, 6)), np.zeros((4, 6)),
                   np.ones((4, 6), bool), np.zeros((4, 6), bool))
    require(t['corrected_count'] == 1 and t['harmed_count'] == 2 and t['accuracy_change_pp'] == -25,
            'both benefit and harm retained; transition identity')
    a, b, c = independent_metrics(y, after_logits.argmax(1))
    m = task_metrics(y, after_logits.argmax(1))
    require(np.allclose([a, b, c], [m['accuracy_percent'], m['macro_f1_percent'], m['balanced_accuracy_percent']]), 'independent class metrics')
    require(task_metrics(y[:0], y[:0])['accuracy_percent'] is None, 'empty subgroup is undefined')

    # Small synthetic grid exercises every report/plot/table cell, never as real evidence.
    per = []
    fake_ids = np.array(['3310', '10474', '100', '200'])
    for seed in range(4):
        for arm in METHODS:
            d = dict(image_ids=fake_ids, labels=y, before_logits=before_logits,
                     after_logits=np.stack([after_logits]*3), rival=np.array([1, 1, 0, 0]),
                     chosen_concepts=np.array([[0, -1, -1, -1, -1], [-1]*5, [0, 1, 2, -1, -1], [0, 1, -1, -1, -1]]),
                     candidate_count=np.array([1, 0, 3, 2]), candidate_mask=np.zeros((4, 112), bool),
                     signed_q=np.zeros((4, 112)), alignment=np.zeros((4, 112)))
            d['candidate_mask'][0, 0] = True
            d['candidate_mask'][2, :3] = True
            d['candidate_mask'][3, :2] = True
            for r in aggregate_endpoint(d, before_logits.argmax(1) == y):
                r.update(seed=seed, method=arm, sealed_P0_R_sign_percent=50., sealed_P0_R_align=0.)
                per.append(r)
    pairs = pair_rows(per)
    require(len(per) == len(pairs) == 720, 'all method/seed/mask/budget/strata cells')
    summary = summarize(per, ['partition', 'budget', 'stratum', 'method'])
    paired_summary = summarize(pairs, ['partition', 'budget', 'stratum', 'contrast'])
    probe = summarize([dict(group='x', metric=-2), dict(group='x', metric=0), dict(group='x', metric=2),
                       dict(group='x', metric=4)], ['group'], ['metric'])[0]
    require(probe['mean'] == 1 and abs(probe['sample_sd']-(20/3)**.5) < 1e-12
            and probe['negative_seeds'] == 1 and probe['positive_seeds'] == 2, 'sample SD and negative differences')
    md = report_text(summary, paired_summary, {}, [], out)
    tex, analysis = latex_text(summary, paired_summary)
    require(all('VAL1196' in text for text in [md, tex, analysis])
            and 'VAL1198' in md and 'VAL1198' in tex and '\\times' in analysis
            and '\t' not in analysis, 'full report/LaTeX coverage and literal LaTeX escapes')
    (out / 'SYNTHETIC_ONLY_REPORT_PREVIEW.md').write_text('SYNTHETIC SMOKE FIXTURE: NOT EXPERIMENT RESULTS\n\n'+md)
    (out / 'SYNTHETIC_ONLY_TABLES.tex').write_text('% SYNTHETIC FIXTURE: NOT FOR PUBLICATION\n'+tex)
    figures(summary, out, synthetic=True)
    return dict(status='PASS', real_evaluation=False, cases=['shared ranking/ties', 'no/few candidates',
        'frozen contexts and parameters', 'independent head sum', 'margin identity', 'multiclass counterexample',
        'correction and harm', 'independent metrics', 'complete report/LaTeX/plot grid', 'sample SD'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT / 'smoke')
    parser.add_argument('--cached-rows', type=int, default=16, choices=[0, 2, 16],
                        help='bounded seed0 B cached-feature replay; 0 uses synthetic tests only')
    args = parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'hide CUDA for CPU smoke')
    out = setup(args.run_dir)
    info = identities()
    inputs = input_paths(info, ['seed0_B'] if args.cached_rows else [])
    guard = ReadOnlyGuard(out, inputs)
    sys.addaudithook(guard.hook)
    start = time.monotonic()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    syntax = []
    for path in sorted(PACKAGE.glob('*.py')):
        ast.parse(path.read_text(), filename=str(path))
        syntax.append(path.name)
    hashes = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    result = dict(status='PASS', AST_checked=syntax, synthetic=synthetic_checks(out))
    if args.cached_rows:
        from .evaluate import cached_inputs, reference, endpoint
        ids, labels, states, reliable, pool, dino, receipt = cached_inputs()
        ref = reference(0, ids, labels, states, reliable)
        began = time.monotonic()
        data, audit = endpoint('seed0_B', info, ref, ids, labels, states, pool, dino, receipt, limit=args.cached_rows)
        require(data['before_logits'].shape == (args.cached_rows, 200)
                and data['after_logits'].shape == (3, args.cached_rows, 200), 'bounded real checkpoint replay')
        result['bounded_real_checkpoint'] = dict(rows=args.cached_rows, endpoint='seed0_B',
            elapsed_seconds=time.monotonic()-began, numerical_audit=audit,
            scientific_full_evaluation=False, candidate_count_min=int(data['candidate_count'].min()),
            candidate_count_max=int(data['candidate_count'].max()))
    # Test the barrier without opening forbidden files or changing any old data.
    denied = 0
    for event, event_args in [('open', (str(ROOT/'data/CUB_200_2011/class_attr_data_10/test.pkl'), 'r', os.O_RDONLY)),
                              ('open', (str(ROOT/'data/CUB_200_2011/class_attr_data_10/val.pkl'), 'r', os.O_RDONLY)),
                              ('open', (str(ROOT/'CUB_HELDOUT_POLARITY_REPORT.md'), 'w', os.O_WRONLY)),
                              ('subprocess.Popen', ('ignored', []))]:
        try:
            guard.hook(event, event_args)
        except PermissionError:
            denied += 1
    require(denied == 4, 'TEST/raw VAL/old-result write/subprocess barriers')
    require(hashes == {str(p.relative_to(ROOT)): sha(p) for p in inputs}, 'sealed input files unchanged')
    require(not torch.cuda.is_initialized(), 'CUDA remains uninitialized')
    result.update(input_hashes_unchanged=True, CUDA_initialized=False, TEST_opened=False,
                  VAL_concept_labels_read=False, elapsed_seconds=time.monotonic()-start)
    write(out/'SMOKE_TEST.json', result)
    print('PASS: bounded CPU smoke; shared ranking, native intervention, metrics/harm, plots/LaTeX, input seals; no GPU/TEST', flush=True)
    print(out/'SMOKE_TEST.json', flush=True)


if __name__ == '__main__':
    main()
