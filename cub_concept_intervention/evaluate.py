"""CPU-only P1 evaluation of fixed epoch20 checkpoints, using sealed feature caches."""
import argparse
import os
from pathlib import Path
import sys
import time
from .common import (ROOT, DEFAULT, P0, MAIN, TOP3, ORIGIN, BASE, METHODS, BUDGETS,
    STAGEA_SHA, LOGIT_ATOL, LOGIT_RTOL, PROB_ATOL, require, sha, array_sha,
    read, write, rows, csv_write, setup, identities, input_paths, ReadOnlyGuard, protocol)


def p0_data(key, ids=None, labels=None):
    import numpy as np
    complete = read(P0 / 'COMPLETE.json')
    path = P0 / (key + '.npz')
    require(sha(path) == complete['artifact_sha256'][path.name], 'sealed P0 geometry: ' + key)
    fields = ['image_ids', 'labels', 'rivals', 'semantic_sign', 'mask', 'signed_q', 'alignment', 'p', 'logits', 'historical_VAL_logits']
    with np.load(path, allow_pickle=False) as z:
        d = {k: np.asarray(z[k])[:1198].copy() for k in fields}
    d['image_ids'] = d['image_ids'].astype(str)
    require(d['image_ids'].shape == d['labels'].shape == (1198,), 'VAL1198 P0 order')
    if ids is not None:
        require(np.array_equal(ids, d['image_ids']) and np.array_equal(labels, d['labels']), 'common VAL image/label order')
    return d


def cached_inputs():
    import numpy as np
    complete, old_hash = read(P0 / 'COMPLETE.json'), read(P0 / 'INPUT_SHA256.json')
    frozen_protocol = read(P0 / 'PROTOCOL.json')
    require(complete['status'] == 'COMPLETE' and complete['TEST_opened'] is False
            and complete['CUDA_initialized'] is False and complete['VAL_concept_labels_read'] is False, 'sealed P0 status')
    require(sha(P0 / 'PROTOCOL.json') == complete['protocol_sha256']
            and frozen_protocol['stagea0_sha256'] == STAGEA_SHA
            and frozen_protocol['epoch'] == 20 and frozen_protocol['updates'] == 1500, 'sealed P0 protocol')
    audit = read(P0 / 'ATTRIBUTE_AUDIT.json')
    path = ORIGIN / 'TRAIN_L_attributes.npz'
    require(sha(path) == old_hash[str(path.relative_to(ROOT))] == read(ORIGIN / 'TRAIN_ONLY_PREFLIGHT.json')['attributes_sha256'], 'TRAIN-L proxy receipt')
    with np.load(path, allow_pickle=False) as z:
        states, reliable = z['states'], z['reliable']
    require(states.shape == reliable.shape == (200, 112), 'class proxy dimensions')
    require(np.isin(states, [0, 1]).all() and reliable.dtype == np.bool_, 'binary proxy and boolean reliability')
    require(array_sha(states) == audit['states_array_sha256'] and array_sha(reliable) == audit['reliable_array_sha256'], 'exact legal P0 proxy arrays')
    require(audit['legal_images'] == 600 and audit['contributors_per_class'] == 3 and audit['TRAIN_U_concepts_indexed'] == 0
            and audit['VAL_concepts_indexed'] == 0 and audit['TEST_opened'] is False, 'P0 permission receipt')
    members = rows(ORIGIN / 'TRAIN_L_attribute_members.csv')
    manifest = rows(ORIGIN / 'TRAIN_manifest.csv')
    for path in [ORIGIN / 'TRAIN_L_attribute_members.csv', ORIGIN / 'TRAIN_manifest.csv']:
        require(sha(path) == old_hash[str(path.relative_to(ROOT))], 'legal membership seal')
    require(len(members) == 600 and {r['image_id'] for r in members} == {r['image_id'] for r in manifest if r['concept_L'] == 'True'}, 'TRAIN-L600 member identity')
    base = p0_data('seed0_B')
    ids, labels = base['image_ids'], base['labels'].astype(np.int64)
    require(len(set(ids.tolist())) == 1198 and all(v in ids for v in ['3310', '10474']), 'fixed image identities')
    manifest_val = rows(TOP3 / 'evaluation/image_manifest.csv')
    require(ids.tolist() == [r['image_id'] for r in manifest_val] and labels.tolist() == [int(r['class_id']) for r in manifest_val], 'VAL manifest alignment')
    pool_receipt = read(P0 / 'pool_cache.json')
    require(sha(P0 / 'pool512.npy') == pool_receipt['sha256'], 'sealed pool512 cache')
    require(pool_receipt['identity']['device'] == 'cpu'
            and pool_receipt['identity']['image_ids'][:1198] == ids.tolist()
            and pool_receipt['identity']['image_sha256'][:1198] == [r['image_sha256'] for r in manifest_val], 'pool identity/order')
    pool = np.load(P0 / 'pool512.npy', allow_pickle=False)[:1198].copy()
    fp, fp_audit = BASE / 'evaluation/VAL_DINO_features.npz', BASE / 'evaluation/VAL_DINO_cache_audit.json'
    require(sha(fp) == read(fp_audit)['cache_sha256'] == old_hash[str(fp.relative_to(ROOT))], 'VAL DINO cache seal')
    with np.load(fp, allow_pickle=False) as z:
        require(z['image_ids'].astype(str).tolist() == ids.tolist()
                and np.array_equal(z['labels'], labels)
                and z['image_sha256'].astype(str).tolist() == [r['image_sha256'] for r in manifest_val], 'DINO cache row identity')
        dino = z['features'].copy()
    require(pool.shape == (1198, 512) and dino.shape == (1198, 768)
            and pool.dtype == dino.dtype == np.float32 and np.isfinite(pool).all() and np.isfinite(dino).all(), 'cached features')
    return ids, labels, states, reliable, pool, dino, pool_receipt


def reference(seed, ids, labels, states, reliable):
    import numpy as np
    from .core import selections
    d = p0_data(f'seed{seed}_B', ids, labels)
    scores = d['historical_VAL_logits'].copy()
    scores[np.arange(len(labels)), labels] = -np.inf
    expected = np.argsort(-scores, axis=1, kind='stable')[:, 0]
    require(np.array_equal(expected, d['rivals'][:, 0]), 'B highest nontrue rival frozen from historical predictions')
    t = states[labels].astype(np.int64) - states[expected]
    mask = reliable[labels] & reliable[expected] & np.isin(t, [-1, 1])
    require(np.array_equal(t, d['semantic_sign'][:, 0]) and np.array_equal(mask, d['mask'][:, 0]), 'same legal semantic mask as P0')
    chosen, count = selections(mask, d['signed_q'][:, 0])
    return dict(rival=expected, semantic_sign=t, candidate_mask=mask,
                chosen_concepts=chosen, candidate_count=count, ranking_abs_q=np.abs(d['signed_q'][:, 0]))


def numeric_comparison(current, previous, ids):
    import numpy as np
    logits, p = current['logits'], current['p']
    changed = np.flatnonzero(logits.argmax(1) != previous['logits'].argmax(1))
    return dict(max_abs_logits=float(np.abs(logits - previous['logits']).max()),
        max_abs_probabilities=float(np.abs(p - previous['p']).max()),
        logit_tolerance_met=bool(np.allclose(logits, previous['logits'], atol=LOGIT_ATOL, rtol=LOGIT_RTOL)),
        probability_tolerance_met=bool(np.allclose(p, previous['p'], atol=PROB_ATOL, rtol=0)),
        changed_predictions=len(changed), changed_image_ids=ids[changed].tolist(),
        previous_predictions=previous['logits'].argmax(1)[changed].tolist(), current_predictions=logits.argmax(1)[changed].tolist(),
        logit_atol=LOGIT_ATOL, logit_rtol=LOGIT_RTOL, probability_atol=PROB_ATOL)


def historical(key, ids, labels):
    import numpy as np
    seed, arm = key.split('_')
    base, receipt, name = ((TOP3, 'VAL_COMPLETE.json', 'predictions_and_geometry.npz') if arm == 'M'
                          else (MAIN, 'FINAL_VAL_COMPLETE.json', 'VAL_predictions.npz'))
    path = base / 'evaluation' / name
    require(sha(path) == read(base / receipt)['artifact_sha256'][name], 'historical GPU prediction seal')
    with np.load(path, allow_pickle=False) as z:
        require(np.array_equal(z['image_ids'].astype(str), ids) and np.array_equal(z['labels'], labels), 'historical GPU order')
        return dict(logits=z[key + '_logits'].copy(), p=z[key + '_p'].copy())


def endpoint(key, info, ref, ids, labels, states, pool, dino, pool_receipt, limit=None):
    import numpy as np
    import torch
    from cub_heldout_polarity.native import forward, backbone_digest
    from .core import intervene
    identity = info[key]
    path = ROOT / identity['path']
    require(sha(path) == identity['checkpoint_sha256'] and sha(path.parent / 'training_audit.json') == identity['training_audit_sha256'], 'checkpoint/receipt SHA ' + key)
    packed = torch.load(path, map_location='cpu', weights_only=False)
    require(packed['epoch'] == 20 and packed['global_step'] == 1500 and packed['arm'] == identity['arm']
            and packed['initial_checkpoint_sha256'] == STAGEA_SHA
            and packed.get('finetune_seed', packed.get('seed')) == identity['finetune_seed'], 'loaded endpoint metadata ' + key)
    s, a = packed['state_dict'], packed['adapter_state_dict']
    require(all(v.device.type == 'cpu' for v in list(s.values()) + list(a.values())), 'CPU checkpoint tensors')
    require(backbone_digest(s) == pool_receipt['identity']['backbone_tensor_sha256'], 'checkpoint matches frozen pool backbone')
    head_keys = {k for k in s if k.startswith('c2y_model.')}
    require(head_keys == {'c2y_model.0.weight', 'c2y_model.0.bias'} and s['c2y_model.0.weight'].shape == (200, 3584), 'original linear task head')
    frozen = p0_data(key, ids, labels)
    for field, expected in [('rivals', ref['rival']), ('mask', ref['candidate_mask']), ('semantic_sign', ref['semantic_sign'])]:
        require(np.array_equal(frozen[field][:, 0], expected), 'shared P0 reference ' + field)
    n = len(ids) if limit is None else min(limit, len(ids))
    nref = {k: v[:n].copy() for k, v in ref.items()}
    ps, ls, afters, qs, aligns, analytic = [], [], [], [], [], []
    zero_norm_candidate_slots = 0
    w = s['c2y_model.0.weight'].reshape(200, 112, 32).numpy().astype(np.float64)
    with torch.inference_mode():
        for lo in range(0, n, 16):
            hi = min(n, lo + 16)
            p, logits, positive, negative = forward(s, a, torch.from_numpy(pool[lo:hi]), torch.from_numpy(dino[lo:hi]))
            original_p = p.clone()
            targets = states[labels[lo:hi]]
            out = intervene(p, positive, negative, s['c2y_model.0.weight'], s['c2y_model.0.bias'], targets, ref['chosen_concepts'][lo:hi])
            require(torch.equal(p, original_p), 'original probabilities modified')
            delta = (positive.double() - negative.double()).numpy()
            v = w[labels[lo:hi]] - w[ref['rival'][lo:hi]]
            q = (v * delta).sum(-1)
            denominator = np.linalg.norm(v, axis=-1) * np.linalg.norm(delta, axis=-1)
            zero_norm_candidate_slots += int(((denominator == 0) & ref['candidate_mask'][lo:hi]).sum())
            alignment = np.divide(ref['semantic_sign'][lo:hi] * q, denominator,
                                  out=np.zeros_like(q), where=denominator != 0)
            from .core import selector
            shifts = []
            for budget in BUDGETS:
                mask = selector(ref['chosen_concepts'][lo:hi], budget)
                shifts.append(((targets.astype(np.float64) - p.numpy().astype(np.float64)) * q * mask).sum(1))
            ps.append(p.numpy()); ls.append(logits.numpy()); afters.append(out.numpy())
            qs.append(q); aligns.append(alignment); analytic.append(np.stack(shifts))
    p, before, after = np.concatenate(ps), np.concatenate(ls), np.concatenate(afters, axis=1)
    q, align = np.concatenate(qs), np.concatenate(aligns)
    require(np.isfinite(after).all() and np.isfinite(before).all() and np.isfinite(p).all(), 'finite outputs')
    hist = historical(key, ids, labels)
    require(np.array_equal(hist['logits'], frozen['historical_VAL_logits']), 'P0 historical logits identity')
    current = dict(logits=before, p=p)
    replay = dict(historical_GPU=numeric_comparison(current, {k: v[:n] for k, v in hist.items()}, ids[:n]),
        sealed_P0_CPU=numeric_comparison(current, {k: frozen[k][:n] for k in ['logits', 'p']}, ids[:n]),
        checkpoint_sha256=identity['checkpoint_sha256'], zero_norm_candidate_slots=zero_norm_candidate_slots)
    expected_shift = np.concatenate(analytic, axis=1)
    index = np.arange(n)
    actual_shift = (after[:, index, labels[:n]].astype(np.float64) - after[:, index, nref['rival']]
                    - (before[index, labels[:n]].astype(np.float64) - before[index, nref['rival']])[None])
    replay['analytic_margin_shift_max_abs_error'] = float(np.abs(actual_shift - expected_shift).max())
    replay['analytic_margin_shift_exact_claimed'] = False
    replay['analytic_margin_shift_note'] = 'FP64 identity compared with native FP32 head; rounding error disclosed, not used to alter logits'
    replay['own_q_vs_sealed_P0_max_abs_error'] = float(np.abs(nref['semantic_sign'] * q - frozen['signed_q'][:n, 0]).max())
    replay['historical_GPU_replay_exact_claimed'] = False
    replay['CUDA_initialized'] = bool(torch.cuda.is_initialized())
    data = dict(image_ids=ids[:n], labels=labels[:n], **nref, before_logits=before, after_logits=after,
        probabilities=p, historical_GPU_logits=hist['logits'][:n], signed_q=nref['semantic_sign'] * q,
        alignment=align, analytic_margin_change=expected_shift)
    require(not torch.cuda.is_initialized(), 'CUDA must remain uninitialized')
    return data, replay


def run(args):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', "launch with CUDA_VISIBLE_DEVICES='' (CPU only)")
    out = setup(args.run_dir)
    require(not (out / 'EVALUATION_COMPLETE.json').exists(), 'completed P1 evaluation exists; summarize/validate it or choose a new run-dir')
    info = identities()
    inputs = input_paths(info)
    guard = ReadOnlyGuard(out, inputs)
    sys.addaudithook(guard.hook)
    import numpy as np
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    before_hash = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    plan = protocol()
    if (out / 'PROTOCOL.json').exists():
        require(read(out / 'PROTOCOL.json') == plan and read(out / 'INPUT_SHA256.json') == before_hash, 'partial run inputs/protocol changed')
    write(out / 'PROTOCOL.json', plan)
    write(out / 'INPUT_SHA256.json', before_hash)
    ids, labels, states, reliable, pool, dino, pool_receipt = cached_inputs()
    masks = [dict(image_id=i, class_id=int(y), VAL1198=1, VAL1197=int(i != '3310'), VAL1196=int(i not in ('3310', '10474')))
             for i, y in zip(ids.tolist(), labels.tolist())]
    csv_write(out / 'VAL_masks.csv', masks)
    artifacts, replay_rows, choice_rows = {}, {}, []
    start = time.monotonic()
    for seed in range(4):
        ref = reference(seed, ids, labels, states, reliable)
        selection_digest = array_sha(ref['chosen_concepts'])
        for i, image_id in enumerate(ids.tolist()):
            choice_rows.append(dict(seed=seed, image_id=image_id, true_class=int(labels[i]), rival_class=int(ref['rival'][i]),
                candidates=int(ref['candidate_count'][i]), **{f'concept_rank{j+1}': int(ref['chosen_concepts'][i, j]) for j in range(5)},
                selection_sha256=selection_digest))
        for arm in METHODS:
            key = f'seed{seed}_{arm}'
            path, receipt = out / (key + '.npz'), out / (key + '_receipt.json')
            if receipt.exists():
                r = read(receipt)
                require(r['protocol'] == plan and r['input_sha256'] == before_hash and sha(path) == r['sha256'], 'partial endpoint receipt ' + key)
                replay_rows[key] = r['numeric_audit']
            else:
                data, audit = endpoint(key, info, ref, ids, labels, states, pool, dino, pool_receipt)
                with path.open('wb') as f:
                    np.savez_compressed(f, **data)
                replay_rows[key] = audit
                write(receipt, dict(protocol=plan, input_sha256=before_hash, sha256=sha(path), numeric_audit=audit))
            artifacts[path.name], artifacts[receipt.name] = sha(path), sha(receipt)
            print(f'CPU_ENDPOINT {key} done; elapsed={time.monotonic()-start:.1f}s; historical_GPU_decisions_changed='
                  f'{replay_rows[key]["historical_GPU"]["changed_predictions"]}', flush=True)
    csv_write(out / 'fixed_B_selections.csv', choice_rows)
    write(out / 'NUMERICAL_AUDIT.json', replay_rows)
    after_hash = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    require(before_hash == after_hash, 'sealed inputs changed during P1')
    write(out / 'ACCESS_AUDIT.json', dict(declared_inputs=list(before_hash), observed_project_input_reads=sorted(guard.reads),
        NPZ_members='P0: geometry/logits/p only; historical GPU: image_ids,labels,seed*_logits,seed*_p only; features: IDs/labels/SHA/features; legal proxy: states/reliable',
        raw_attributes_read=False, VAL_concept_labels_read=False, TEST_opened=False,
        no_image_or_backbone_inference=True, CUDA_initialized=bool(torch.cuda.is_initialized()), input_hashes_unchanged=True))
    for name in ['PROTOCOL.json', 'INPUT_SHA256.json', 'VAL_masks.csv', 'fixed_B_selections.csv', 'NUMERICAL_AUDIT.json', 'ACCESS_AUDIT.json']:
        artifacts[name] = sha(out / name)
    write(out / 'EVALUATION_COMPLETE.json', dict(status='COMPLETE', artifact_sha256=artifacts,
        input_hashes_unchanged=True, TEST_opened=False, GPU_used=False, VAL_concept_labels_read=False,
        checkpoint_identities=info, environment=dict(torch=torch.__version__, numpy=np.__version__, threads=args.threads),
        elapsed_seconds=time.monotonic()-start))
    print('EVALUATION_COMPLETE', out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, default=DEFAULT)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    require(args.threads > 0, 'positive CPU thread count')
    run(args)


if __name__ == '__main__':
    main()
