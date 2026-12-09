"""Owner CLI for the frozen CUB audit. --check-inputs reads metadata and integrity bytes only."""
import argparse
import csv
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

from cub_heldout_polarity.common import ROOT, guard, require, sha, write
from .inputs import (ANCHORS, ARMS, FROZEN_FILES, KS, OUT, POOL, SCHEMA, SEEDS, val_arrays,
                     verify_inputs)

REASONS = ('invalid_proxy', 'zero_attribute_difference', 'zero_weight_difference', 'zero_context', 'insufficient')
CORE_FILES = ('config.json', 'data_permission_audit.json', 'per_image_geometry.csv',
              'per_concept_geometry.csv', 'per_seed_position_distribution.csv',
              *(f'FT{s}_margin.json' for s in SEEDS), *(f'FT{s}_{a}.npz' for s in SEEDS for a in ARMS))


def extract(out, seed, arm, endpoint, pool, features, historical, digest):
    import numpy as np
    import torch
    from cub_heldout_polarity.evaluate import load_endpoint
    from cub_heldout_polarity.native import forward, backbone_digest
    packed = load_endpoint(endpoint)
    state = packed['state_dict']
    require(backbone_digest(state) == digest, 'pool backbone')
    batches = []
    with torch.inference_mode():
        for i in range(0, len(pool), 16):
            batches.append(forward(state, packed['adapter_state_dict'],
                                   torch.from_numpy(pool[i:i+16]), torch.from_numpy(features[i:i+16])))
    p, logits, pos, neg = (torch.cat(parts).numpy() for parts in zip(*batches))
    weight = state['c2y_model.0.weight'].numpy().reshape(200, 112, 32)
    n = len(pool)
    require(p.shape == (n,112) and pos.shape == neg.shape == (n,112,32)
            and logits.shape == (n,200), 'native endpoint shapes')
    require(all(np.isfinite(a).all() for a in (p, logits, pos, neg, weight))
            and ((p >= 0) & (p <= 1)).all(), 'native endpoint outputs')
    require(np.array_equal(logits.argmax(1), historical.argmax(1)), 'decision mismatch')
    np.savez(out/f'FT{seed}_{arm}.npz', logits=logits, p=p, positive=pos, negative=neg, W=weight)
    return weight.astype('d'), pos.astype('d') - neg.astype('d')


def outcome(b, model):
    if b:
        return 'persistent_correct' if model else 'worsened'
    return 'corrected' if model else 'persistent_error'


def open_tables(out, files):
    from .distribution import DESCRIPTORS, HITS
    from .math import METRICS, RESIDUALS
    base = ['seed', 'image', 'K']
    layouts = {
        'per_concept_geometry.csv': [*base, 'concept', 'arm', 'n', 'rivals', 'shared_rivals', 'status',
                                     *REASONS, *METRICS, 'pair_cos', *RESIDUALS],
        'per_image_geometry.csv': [*base, 'arm', 'margin', 'quartile', 'D_outcome', 'M_outcome',
                                   'n', 'positions', *METRICS, *DESCRIPTORS, *HITS],
        'per_seed_position_distribution.csv': ['seed','K','arm','eligible_images','positions',*DESCRIPTORS,*HITS]}
    writers = []
    for name, fields in layouts.items():
        writer = csv.writer(files.enter_context((out/name).open('x', newline='')))
        writer.writerow(fields)
        writers.append(writer)
    return writers


def analyze(out, seed, val, proxy, reliable, saved, models, writers, counts, maxima):
    import numpy as np
    from cub_heldout_polarity.metrics import rivals
    from .distribution import DESCRIPTORS, HITS, INDEX, VARIABLES, position_statistics
    from .math import METRICS, endpoint_cache, image_geometry
    concepts, images, distributions = writers
    y = np.array([int(r['class_id']) for r in val])
    scores = [saved[f'seed{seed}_{a}'] for a in ARMS]
    ranks = rivals(scores[0], y, max(KS))
    require(ranks.shape == (len(val), max(KS)) and (ranks != y[:,None]).all() and
            (np.diff(np.sort(ranks, axis=1), axis=1) > 0).all(), 'B nontrue rival ranking')
    margins = scores[0][np.arange(len(y)), y] - scores[0][np.arange(len(y)), ranks[:, 0]]
    cuts = np.quantile(margins, [.25, .5, .75], method='linear')
    write(out/f'FT{seed}_margin.json', cuts.tolist())
    correct = np.array([s.argmax(1) == y for s in scores])
    caches = [endpoint_cache(weight, proxy) for weight, _ in models]
    pooled = {K:[] for K in KS}
    empty = np.empty((0, len(ARMS), len(METRICS)))
    descriptors = (*DESCRIPTORS, *HITS)
    for i, record in enumerate(val):
        label, ranked = int(y[i]), ranks[i]
        quartile = int(np.searchsorted(cuts, margins[i], side='right')) + 1
        outcomes = [outcome(correct[0,i], v) for v in correct[1:,i]]
        t = proxy[label] - proxy[ranked]
        legal = reliable[label] & reliable[ranked]
        opposed = legal & np.isin(t, (-1, 1))
        norms = np.stack([np.linalg.norm(w[label] - w[ranked], axis=-1) for w, _ in models])
        shared = opposed & (norms > 0).all(axis=0)
        delta = np.stack([d[i] for _, d in models])
        dn = np.linalg.norm(delta, axis=-1)
        for K in KS:
            base = [seed, record['image_id'], K]
            candidates = json.dumps(ranked[:K].tolist())
            groups = defaultdict(list)
            for k in range(proxy.shape[1]):
                classes = ranked[:K][shared[:K,k]].tolist()
                members = json.dumps(classes)
                canonical = tuple(sorted(classes))
                order = [canonical.index(r) for r in classes] if tuple(classes) != canonical else None
                n = len(classes)
                joint = n >= 2 and (dn[:,k] > 0).all()
                status = 'insufficient' if n < 2 else ('ok' if joint else 'zero_context')
                values = []
                for a, arm in enumerate(ARMS):
                    tally = counts.setdefault(f'{seed}/{K}/{arm}', Counter(solver_failure=0))
                    reasons = [int((~legal[:K,k]).sum()), int((legal[:K,k] & (t[:K,k] == 0)).sum()),
                               int((opposed[:K,k] & (norms[a,:K,k] == 0)).sum()), int(dn[a,k] == 0), int(n < 2)]
                    tally.update(dict(zip(REASONS, reasons)))
                    tally['status_'+status] += 1
                    result = {}
                    if n >= 2:
                        stage = 'solver_failure'
                        try:
                            hull = caches[a](label, k, canonical)
                            stage = 'image_geometry_failure'
                            direction = delta[a,k]/dn[a,k] if dn[a,k] else None
                            result = image_geometry(hull, direction, order)
                        except (ArithmeticError, np.linalg.LinAlgError) as exc:
                            tally[stage] += 1
                            write(out/'STOP.json', dict(seed=seed, image=record['image_id'], K=K, arm=arm,
                                  concept=k, rivals=classes, stage=stage, reason=str(exc), counts=counts))
                            raise
                        for field in maxima:
                            maxima[field] = max(maxima[field], result[field])
                        if direction is not None:
                            tally['worst_signed_evaluations'] += 1
                        if joint:
                            values.append([result[m] for m in METRICS])
                    concepts.writerow(base + [k, arm, n, candidates, members, status] + reasons +
                                      [result.get(m) for m in METRICS] +
                                      [json.dumps(result['pair_cos']) if result else ''] +
                                      [result.get(m) for m in maxima])
                if joint:
                    groups[n].append(values)
            all_positions = [v for group in groups.values() for v in group]
            for stratum, rows in [('all', all_positions), *groups.items()]:
                values = np.asarray(rows) if rows else empty
                subset = np.take(values, INDEX, axis=2)
                stats = position_statistics(subset)
                if stratum == 'all' and rows:
                    pooled[K].append(subset)
                means = values.mean(axis=0) if rows else [[None]*len(METRICS)]*len(ARMS)
                for a, arm in enumerate(ARMS):
                    images.writerow(base + [arm, margins[i], quartile, *outcomes, stratum, len(rows)] +
                                    list(means[a]) + [stats[a][field] for field in descriptors])
    for K, blocks in pooled.items():
        values = np.concatenate(blocks) if blocks else np.empty((0, len(ARMS), len(VARIABLES)))
        for arm, row in zip(ARMS, position_statistics(values)):
            tally = counts[f'{seed}/{K}/{arm}']
            require(sum(tally['status_'+s] for s in ('ok','insufficient','zero_context')) ==
                    len(val)*proxy.shape[1] and tally['status_ok'] == len(values), 'position accounting')
            distributions.writerow([seed, K, arm, len(blocks), len(values), *(row[f] for f in descriptors)])
    cache_stats = {}
    for arm, cache in zip(ARMS, caches):
        info = cache.cache_info()
        required = sum(counts[f'{seed}/{K}/{arm}']['status_'+s] for K in KS for s in ('ok','zero_context'))
        require(info.hits + info.misses == required, 'hull cache accounting')
        cache_stats[f'seed{seed}_{arm}'] = dict(hits=info.hits, solves=info.misses, max_entries=info.maxsize)
        cache.cache_clear()
    return cache_stats


def run(out, *, check_inputs=False):
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'use CPU launch command')
    runtime = out/'runtime'
    runtime.mkdir()
    for key in ('TMPDIR','MPLCONFIGDIR','TORCHINDUCTOR_CACHE_DIR'):
        os.environ[key] = str(runtime)
    tempfile.tempdir = str(runtime)
    with guard(out, [*ANCHORS, *FROZEN_FILES, POOL], []) as access:
        from .math import RESIDUALS, check
        check()
        val, info, pool, provenance = verify_inputs(access, load_features=not check_inputs)
        if check_inputs:
            access.clean()
            print(json.dumps(dict(verified_endpoints=len(info), pool=provenance['pool'], access_denials=len(access.events),
                                  access_audit_directory=str(access.log)), indent=2))
            return
        import numpy as np
        import torch
        from importlib.metadata import version
        from .distribution import LEVELS, THRESHOLDS
        torch.set_num_threads(4)
        features, proxy, reliable, saved, members = val_arrays(val)
        write(out/'config.json', dict(schema=SCHEMA, seeds=SEEDS, arms=ARMS, K=KS, primary_K=3,
              torch=str(torch.__version__), numpy=np.__version__, pandas=version('pandas'),
              device='cpu', threads=torch.get_num_threads(), batch_size=16,
              inputs=provenance['integrity_sha256'], checkpoints=info,
              quantiles_percent=LEVELS, quantile_method='linear', inclusive_descriptive_thresholds=THRESHOLDS,
              distribution_support='shared valid rivals >=2, nonzero context in all three endpoints',
              image_ids=[r['image_id'] for r in val], task_labels=[int(r['class_id']) for r in val],
              sources={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')}))
        counts, maxima, cache_stats = {}, dict.fromkeys(RESIDUALS, 0.), {}
        with ExitStack() as files:
            writers = open_tables(out, files)
            for seed in SEEDS:
                models = [extract(out, seed, arm, info[f'seed{seed}_{arm}'], pool, features,
                                  saved[f'seed{seed}_{arm}'], provenance['backbone']) for arm in ARMS]
                cache_stats.update(analyze(out, seed, val, proxy, reliable, saved, models, writers, counts, maxima))
                print(f'FT{seed} complete', flush=True)
                del models
        require(not torch.cuda.is_initialized(), 'unexpected CUDA initialization')
        access.clean()
        write(out/'data_permission_audit.json', dict(**provenance, npz_members_decoded=members,
              proxy='original TRAIN-L600 states/reliable', VAL_attribute_reads=0, TEST_reads=0,
              access_denials=len(access.events), counts=counts, residual_max=maxima, hull_cache=cache_stats))
    write(out/'COMPLETE.json', dict(schema=SCHEMA, sha256={name:sha(out/name) for name in CORE_FILES}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs', action='store_true', help='verify provenance without decoding features')
    if parser.parse_args().check_inputs:
        audit_dir = Path(tempfile.mkdtemp(prefix='geometry_preflight_')).resolve()
        run(audit_dir, check_inputs=True)
        return
    OUT.mkdir(parents=True, exist_ok=False)
    try:
        run(OUT)
    except Exception as exc:
        if not (OUT/'STOP.json').exists():
            write(OUT/'STOP.json', dict(reason=str(exc), kind=type(exc).__name__))
        raise


if __name__ == '__main__':
    main()
