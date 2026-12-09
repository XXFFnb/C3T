"""Frozen conditions and authenticated inputs. Only standard-library imports at process entry."""
import csv
import os
import tempfile
from pathlib import Path

from cub_heldout_polarity.common import ROOT, ORIGIN, MAIN, DEFAULT, STAGEA_SHA, guard, read, rows, sha, write
from geometry_audit.inputs import ANCHORS, ARMS, MANIFESTS, OUT as PHASE1, PROXY, SEEDS, TRAIN_PREFLIGHT

OUT = ROOT/'polarity_intervention/runs/stagea0_ft0123'
SCHEMA = 'semantic-polarity-intervention-v1'
SEAL = PHASE1/'SUMMARY_COMPLETE.json'
SEAL_SHA = '15ecac4b1674628228b342ae483be3fefade2dd31469303469a61a14cd48ab5d'
INDEX = DEFAULT/'INPUT_SHA256.json'
ATTR = DEFAULT/'ATTRIBUTE_AUDIT.json'
STAGEA = ROOT/'clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt'
CERT = ROOT/'cub_image_level_intervention/runs/val1196_cert4/audit.json'
CERT_SHA = 'e7033921dcfd204184353824109f1ab26a5629e2954478174f35b12086e0f571'
FRACTIONS = (0., .1, .25, .5)
PRIMARY = .25
RANDOM_SEEDS = (101, 211, 307, 401, 503)
# Each entry is (control, fraction, random tangent seed); -1 denotes a deterministic control.
SETTINGS = (('A', 0., -1), *[(arm, f, noise) for f in FRACTIONS for arm in ('B','C','D')
                              for noise in (RANDOM_SEEDS if arm == 'C' else (-1,))])
KEYS = tuple(f'FT{s}_{a}' for s in SEEDS for a in ARMS)
PRED_INPUTS = (SEAL, PHASE1/'COMPLETE.json', INDEX, ATTR, TRAIN_PREFLIGHT, PROXY, STAGEA, *MANIFESTS)
BRANCHES = ('native_p', 'fixed_p')


def require(ok, message):
    if not ok:
        raise RuntimeError('POLARITY_INTERVENTION_STOP '+str(message))


def verify(path, digest):
    require(path.is_file() and sha(path) == digest, 'missing or changed '+str(path))


def boundary(out, allowed):
    runtime = out/'runtime'
    runtime.mkdir(exist_ok=True)
    for name in ('TMPDIR', 'MPLCONFIGDIR','TORCHINDUCTOR_CACHE_DIR'):
        os.environ[name] = str(runtime)
    tempfile.tempdir = str(runtime)
    return guard(out, allowed, [])


def phase1_seals():
    verify(SEAL, SEAL_SHA)
    summary = read(SEAL)
    require(summary['schema'] == 'multi-rival-polarity-geometry-v2', 'Phase 1 version')
    complete = PHASE1/'COMPLETE.json'
    verify(complete, summary['sha256'][complete.name])
    return summary['sha256'], read(complete)['sha256']


def inputs(access):
    _, artifacts = phase1_seals()
    verify(INDEX, ANCHORS[INDEX])
    verify(ATTR, ANCHORS[ATTR])
    frozen = read(INDEX)
    for path in (PROXY, TRAIN_PREFLIGHT, *MANIFESTS):
        verify(path, frozen[str(path.relative_to(ROOT))])
    verify(STAGEA, STAGEA_SHA)
    pre = read(TRAIN_PREFLIGHT)
    require(pre['contributor_images'] == 600 and pre['contributors_per_class'] == 3 and
            not pre['VAL_opened'] and not pre['TEST_opened'] and pre['attributes_sha256'] == sha(PROXY)
            and pre['legal_L_targets_sha256'] == read(ATTR)['legal_L_targets_sha256'], 'proxy lineage')
    single, multi = map(read, MANIFESTS)
    info = {}
    for s in SEEDS:
        signatures = []
        for a in ARMS:
            key = f'FT{s}_{a}'
            item = (multi if a == 'M' else single)[f'seed{s}_{a}']
            require((item['stagea_seed'],item['finetune_seed'],item['arm'],item['epoch'],
                     item['optimizer_updates'],item['strict_loaded']) == (0,s,a,20,1500,True), key)
            model = ROOT/item['path']
            audit = model.parent/'training_audit.json'
            cache = PHASE1/(key+'.npz')
            access.allowed.update(p.resolve() for p in (model,audit,cache))
            for p, h in ((model,item['checkpoint_sha256']), (audit,item['training_audit_sha256'])):
                require(h == frozen[str(p.relative_to(ROOT))], 'checkpoint origin '+key)
                verify(p,h)
            verify(cache, artifacts[cache.name])
            log = read(audit)
            require(log['initial_checkpoint_sha256'] == STAGEA_SHA and log['arm'] == a and
                    log['status'] == 'COMPLETE' and not log['VAL_opened'] and not log['TEST_opened'], key)
            signatures.append((log['initial_state_sha256'],log['adapter_initial_sha256'],log['schedule_sha256'],
                               tuple(x['sample_and_seed_sha256'] for x in log['data_receipts'])))
            info[key] = item
        require(signatures.count(signatures[0]) == 3, 'unmatched FT arms')
    return info, artifacts


def proxy_arrays():
    import numpy as np
    from cub_heldout_polarity.data import array_sha
    with np.load(PROXY, allow_pickle=False) as z:
        states, reliable = z['states'].astype(np.int8), z['reliable']
    audit = read(ATTR)
    require(states.shape == reliable.shape == (200,112) and reliable.dtype == bool and
            array_sha(states) == audit['states_array_sha256'] and array_sha(reliable) == audit['reliable_array_sha256'],
            'original reliable proxy')
    return states, reliable


def source_hashes():
    sources = list(Path(__file__).parent.glob('*.py'))
    sources.extend(ROOT/p for p in (
        'geometry_audit/inputs.py','cub_heldout_polarity/common.py','cub_heldout_polarity/data.py',
        'cub_heldout_polarity/evaluate.py','cub_heldout_polarity/metrics.py','c3t_strong_teacher_kd/guard.py',
        'cub_image_level_intervention/annotations.py','cub_image_level_intervention/metrics.py',
        'cub_concept_intervention/core.py'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sources}


def csv_out(path, data):
    require(len(data) > 0, 'empty table')
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def phase1_absolute():
    seals, _ = phase1_seals()
    path = PHASE1/'cross_seed_summary.csv'
    verify(path, seals[path.name])
    records = []
    for r in rows(path):
        if r['K'] not in ('3','5','10') or r['n'] != 'all' or r['outcome'] not in ('persistent_error','persistent_correct'):
            continue
        for method, suffix in [(r['arm'], '_mean'), ('B', '_B_mean')]:
            base_suffix = '_B' if method == 'B' else ''
            metrics = ('rho','worst_signed','gap')
            records.append(dict(K=r['K'], contrast='B_to_'+r['arm'], endpoint=method, group=r['outcome'],
                margin_quartile=r['quartile'], contributing_FTs=r['seeds_observed'],
                **{f'FT{s}_images':r[f'ft{s}_eligible_images'] for s in SEEDS},
                **{m:r[m+suffix] for m in metrics}, **{m+'_sd':r[m+base_suffix+'_sd'] for m in metrics},
                **{f'FT{s}_{m}':r[f'ft{s}_{m}'+base_suffix] for s in SEEDS for m in metrics}))
    require(len(records) == 120, 'Phase 1 absolute strata')
    return records
