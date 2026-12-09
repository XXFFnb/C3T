"""Offline task, polarity and image-concept evaluation after all intervention predictions are sealed."""
from collections import Counter
import hashlib
import os

from cub_heldout_polarity.common import ROOT, MAIN, ORIGIN, read, rows, sha, write
from geometry_audit.inputs import ANCHORS, VAL_MANIFEST
from .common import (ATTR, BRANCHES, CERT, CERT_SHA, INDEX, KEYS, OUT, PHASE1, PROXY, SCHEMA, SEAL,
                     SEEDS, SETTINGS, boundary, csv_out, phase1_absolute, phase1_seals, proxy_arrays,
                     require, source_hashes, verify)
from .predict import digest_context, endpoint_arrays

B_PRED = MAIN/'evaluation/VAL_predictions.npz'
ORDER = ORIGIN/'concept_order.json'
ANNOT_INDEX = ROOT/'cub_image_level_intervention/val1196_annotation_ranges.csv'
ANNOT_SOURCE = ROOT/'data/CUB_200_2011/attributes/image_attribute_labels.txt'


def score_inputs(access):
    import numpy as np
    from cub_heldout_polarity.data import array_sha
    from cub_heldout_polarity.metrics import rivals
    from cub_image_level_intervention.annotations import SOURCE_SIZE, load_annotations
    seal = read(OUT/'PREDICTIONS_COMPLETE.json')
    expected = {'config.json','prediction_audit.json','position_exceptions.csv',*(k+'.npz' for k in KEYS)}
    require(seal['schema'] == SCHEMA and set(seal['sha256']) == expected, 'incomplete predictions')
    for name,h in seal['sha256'].items():
        verify(OUT/name,h)
    cfg = read(OUT/'config.json')
    require(cfg['sources'] == source_hashes() and [tuple(x) for x in cfg['settings']] == list(SETTINGS),
            'changed condition or source after prediction')
    _, artifacts = phase1_seals()
    # Label-bearing inputs first become available here, after verifying the prediction seal.
    score_paths = [PHASE1/'config.json',PHASE1/'cross_seed_summary.csv',VAL_MANIFEST,B_PRED,INDEX,
                   ORDER,CERT,ANNOT_INDEX,ANNOT_SOURCE,ATTR,PROXY,*(PHASE1/(k+'.npz') for k in KEYS)]
    access.allowed.update(p.resolve() for p in score_paths)
    verify(INDEX,ANCHORS[INDEX])
    frozen = read(INDEX)
    for path in (PROXY,VAL_MANIFEST,B_PRED):
        verify(path,frozen[str(path.relative_to(ROOT))])
    verify(ATTR,ANCHORS[ATTR])
    verify(PHASE1/'config.json',artifacts['config.json'])
    origin = read(PHASE1/'config.json')
    val = rows(VAL_MANIFEST)
    ids = [r['image_id'] for r in val]
    y = np.array([int(r['class_id']) for r in val])
    require(ids == origin['image_ids'] and y.tolist() == origin['task_labels'] and len(set(ids)) == len(ids) == 1198,
            'VAL1198 label alignment')
    for key in KEYS:
        verify(PHASE1/(key+'.npz'),artifacts[key+'.npz'])
        require(cfg['native_archives'][key] == artifacts[key+'.npz'] and
                cfg['checkpoints'][key] == origin['checkpoints']['seed'+key[2:]], 'Phase 1 endpoint mismatch')
    with np.load(B_PRED, allow_pickle=False) as archive:
        require(list(map(str,archive['image_ids'])) == ids and np.array_equal(archive['labels'],y), 'B reference alignment')
        competitors = {s:rivals(archive[f'seed{s}_B_logits'],y,3) for s in SEEDS}
    verify(CERT,CERT_SHA)
    cert = read(CERT)
    verify(ANNOT_INDEX,cert['val_range_index_sha256'])
    require(ANNOT_SOURCE.stat().st_size == SOURCE_SIZE, 'image annotation source layout')
    verify(ORDER,cert['concept_order_sha256'])
    keep = ~np.isin(ids,[str(i) for i in cert['exclusions']])
    require(keep.sum() == 1196 and cert['certainty'] == 4, 'image-level label scope')
    mapping = [dict(model_slot=r['native_slot'],raw_attribute_id=r['raw_attribute_id_one_based'])
               for r in read(ORDER)['slots']]
    require([m['model_slot'] for m in mapping] == list(range(112)), 'certified concept order')
    truth, valid, conflicts, record = load_annotations(np.asarray(ids)[keep],mapping)
    require(array_sha(truth) == cert['target_sha256'] and array_sha(valid) == cert['valid_mask_sha256']
            and record == cert['annotation_access'] and conflicts == cert['certainty4_conflicting_slots'],
            'image-level certainty-4 reference')
    return y, competitors, keep, truth, valid, dict(**record, valid_slots=int(valid.sum()),
           covered_images=int(valid.any(1).sum()), conflicts=conflicts, target_sha256=cert['target_sha256'],
           valid_sha256=cert['valid_mask_sha256'], TEST_annotation_payloads_read=0)


def polarity_reference(w, states, reliable, y, rivals):
    import numpy as np
    from .rotation import norm, unit
    v = w[y,None].astype('d')-w[rivals].astype('d')
    length = norm(v)
    sign = states[y,None]-states[rivals]
    legal = reliable[y,None] & reliable[rivals]
    valid = legal & np.isin(sign,(-1,1)) & (length > 0)
    return sign[...,None]*unit(v,length), valid


def add_image_means(total, name, values, mask):
    import numpy as np
    axes = tuple(range(1, mask.ndim))
    counts = mask.sum(axis=axes)
    used = counts > 0
    total[name+'_images'] += int(used.sum())
    total[name+'_slots'] += int(counts.sum())
    total[name+'_alignment'] += float((np.where(mask,values,0.).sum(axis=axes)[used]/counts[used]).sum())
    total[name+'_positive'] += float((((values > 0) & mask).sum(axis=axes)[used]/counts[used]).sum())


def polarity_metrics(key, data, proxy, reliable, y, ranks, receipt):
    import numpy as np
    from .rotation import norm, semantic_head, unit, variants
    g, supported, _ = semantic_head(data['W'],proxy,reliable)
    totals = [Counter() for _ in SETTINGS]
    digests = [hashlib.sha256() for _ in SETTINGS]
    for i in range(0,len(y),16):
        sl = slice(i,i+16)
        u, valid = polarity_reference(data['W'],proxy,reliable,y[sl],ranks[sl])
        # The generator takes the same label-free inputs as the prediction process.
        for j,(plus,minus,_,_) in enumerate(variants(data['positive'][sl],data['negative'][sl],g,supported,i)):
            digest_context(digests[j],plus,minus)
            d = plus.astype('d')-minus.astype('d')
            length = norm(d)
            x = unit(d,length)
            add_image_means(totals[j],'semantic',(x*g).sum(-1),supported & (length>0))
            signed = (u*x[:,None]).sum(-1)
            add_image_means(totals[j],'rival',signed,valid & (length[:,None]>0))
            worst = np.where(valid,signed,np.inf).min(axis=1)
            add_image_means(totals[j],'worst',worst,(valid.sum(axis=1) >= 2) & (length > 0))
    for j,record in enumerate(totals):
        require(SETTINGS[j] == tuple(receipt[j]['setting']) and digests[j].hexdigest() == receipt[j]['context_sha256'],
                f'offline polarity differs from frozen rotation {key} {SETTINGS[j]}')
        for name in ('semantic','rival','worst'):
            for suffix in ('alignment','positive'):
                field = name+'_'+suffix
                record[field] = record[field]/record[name+'_images'] if record[name+'_images'] else None
        record['worst_signed'] = record.pop('worst_alignment')
        require(record['worst_slots'] == totals[0]['worst_slots'] and record['worst_images'] == totals[0]['worst_images'],
                'changed within-endpoint multi-rival support')
        record['gap_change'] = totals[0]['worst_signed']-record['worst_signed'] if record['worst_images'] else None
    return totals


def task_scores(logits, y, original):
    import numpy as np
    from cub_concept_intervention.core import task_metrics
    pred = logits.argmax(1)
    correct, baseline = pred == y, original == y
    stat = task_metrics(y,pred,classes=logits.shape[1])
    scored = logits.astype('d')
    row = np.arange(len(y))
    true = scored[row,y].copy()
    scored[row,y] = -np.inf
    margin = true-scored.max(1)
    corrected, worsened = int((~baseline & correct).sum()), int((baseline & ~correct).sum())
    require(corrected-worsened == int(correct.sum()-baseline.sum()), 'paired decisions')
    return dict(accuracy_pct=stat['accuracy_percent'], macro_f1_pct=stat['macro_f1_percent'],
                balanced_accuracy_pct=stat['balanced_accuracy_percent'], margin=float(margin.mean()),
                corrected=corrected,worsened=worsened,correct=int(correct.sum()),images=len(y))


def run_score(access):
    import numpy as np
    from cub_image_level_intervention.metrics import concept_metrics
    y,competitors,keep,truth,valid,annotation = score_inputs(access)
    proxy,reliable = proxy_arrays()
    audit = read(OUT/'prediction_audit.json')['endpoints']
    result = []
    for key in KEYS:
        seed,model = int(key[2]),key[-1]
        data = endpoint_arrays(key)
        polarity = polarity_metrics(key,data,proxy,reliable,y,competitors[seed],audit[key]['conditions'])
        with np.load(OUT/(key+'.npz'),allow_pickle=False) as archive:
            p, native, fixed = (archive[n] for n in ('p','logits','fixed_logits'))
        require(p.shape == (len(SETTINGS),*data['p'].shape) and
                native.shape == fixed.shape == (len(SETTINGS),*data['logits'].shape), 'prediction matrix '+key)
        original = data['logits'].argmax(1)
        fixed_concept = concept_metrics(data['p'][keep],truth,valid)
        for j,(arm,f,noise) in enumerate(SETTINGS):
            moved_concept = concept_metrics(p[j,keep],truth,valid)
            for mode,scores,concept in zip(BRANCHES,(native[j],fixed[j]),(moved_concept,fixed_concept)):
                row = dict(seed=seed,model=model,control=arm,fraction=f,random_seed=noise,probability=mode)
                result.append(dict(**row,**task_scores(scores,y,original),**concept,**polarity[j]))
        print(key,'offline scores complete',flush=True)
    require(len(result) == len(KEYS)*len(SETTINGS)*len(BRANCHES), 'incomplete evaluation')
    csv_out(OUT/'per_seed_metrics.csv',result)
    csv_out(OUT/'phase1_absolute.csv',phase1_absolute())
    write(OUT/'evaluation_access.json',dict(annotation=annotation, class_labels='sealed VAL1198, offline only',
          TRAIN_L_proxy_used_as_image_truth=False, prediction_seal=sha(OUT/'PREDICTIONS_COMPLETE.json'),
          authorized_inputs=sorted(map(str,access.allowed)),denials=len(access.events)))
    access.clean()


def main():
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'use CPU-only command')
    require((OUT/'PREDICTIONS_COMPLETE.json').is_file(), 'complete predictions before evaluation')
    with boundary(OUT,[SEAL,PHASE1/'COMPLETE.json']) as access:
        run_score(access)
    write(OUT/'EVALUATION_COMPLETE.json',dict(schema=SCHEMA,sha256={n:sha(OUT/n) for n in (
        'per_seed_metrics.csv','phase1_absolute.csv','evaluation_access.json','PREDICTIONS_COMPLETE.json')}))


if __name__ == '__main__':
    main()
