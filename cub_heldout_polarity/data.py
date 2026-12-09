"""TRAIN-L-only semantic reference and cached feature identities."""
import hashlib
import pickle
from .common import ROOT, MAIN, TOP3, ORIGIN, BASE, read, rows, require, sha


def array_sha(value):
    value = value.copy(order='C')
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(value.shape).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def attribute_reference():
    import numpy as np
    c = read(ROOT/'dino_sscbe/protocol.json')
    require(sha(ROOT/c['train']) == c['train_sha256'], 'TRAIN pickle identity')
    preflight = read(ORIGIN/'TRAIN_ONLY_PREFLIGHT.json')
    require(sha(ORIGIN/'TRAIN_manifest.csv') == preflight['TRAIN_manifest_sha256'], 'TRAIN manifest')
    require(sha(ORIGIN/'concept_order.json') == preflight['concept_order_sha256'], 'native concept ordering')
    chosen = list(map(int, read(ROOT/c['seed_sources']['0']['provenance'])['L_membership']))
    require(len(chosen) == len(set(chosen)) == 600, 'TRAIN-L600 membership')
    chosen_set = set(chosen)
    manifest = rows(ORIGIN/'TRAIN_manifest.csv')
    members = rows(ORIGIN/'TRAIN_L_attribute_members.csv')
    require(chosen_set == {int(r['global_index']) for r in members}
            == {i for i, r in enumerate(manifest) if r['concept_L']=='True'}, 'TRAIN-L permission agreement')
    # The historical pickle contains all records. Only the 600 authorized attribute_label fields are indexed.
    with (ROOT/c['train']).open('rb') as stream:
        raw = pickle.load(stream)
    require(len(raw) == len(manifest) == 4796, 'TRAIN count')
    targets = np.full((len(raw), 112), np.nan, np.float32)
    for i, entry in enumerate(raw):
        r = manifest[i]
        require(str(entry['id']) == r['image_id'] and int(entry['class_label']) == int(r['class_id']),
                'TRAIN metadata order')
        if i in chosen_set:
            a = np.asarray(entry['attribute_label'], dtype=np.float32)
            require(a.shape == (112,) and np.isfinite(a).all() and np.isin(a, [0, 1]).all(), 'legal L binary labels')
            targets[i] = a
    del raw
    legal = np.array([i in chosen_set for i in range(len(manifest))])
    require(np.isnan(targets[~legal]).all(), 'U labels must remain unread')
    require(array_sha(targets[legal]) == preflight['legal_L_targets_sha256'], 'legal L target hash')
    labels = np.array([int(r['class_id']) for r in manifest])
    states, reliable = np.full((200,112), -1, np.int8), np.zeros((200,112), bool)
    for y in range(200):
        values = targets[legal&(labels==y)]
        require(values.shape == (3,112), 'three legal contributors per class')
        ok = (np.isfinite(values)&np.isin(values, [0,1])).all(0)&(values==values[:1]).all(0)
        reliable[y] = ok
        states[y,ok] = values[0,ok].astype(np.int8)
    require(sha(ORIGIN/'TRAIN_L_attributes.npz') == preflight['attributes_sha256'], 'old attribute reference identity')
    with np.load(ORIGIN/'TRAIN_L_attributes.npz', allow_pickle=False) as old:
        require(np.array_equal(old['states'], states) and np.array_equal(old['reliable'], reliable), 'reference replay')
    train_l = [r for i,r in enumerate(manifest) if legal[i]]
    return states, reliable, train_l, dict(legal_images=600, classes=200, contributors_per_class=3,
        reliable_slots=int(reliable.sum()), states_array_sha256=array_sha(states),
        reliable_array_sha256=array_sha(reliable), legal_L_targets_sha256=array_sha(targets[legal]),
        TRAIN_U_concepts_indexed=0, VAL_concepts_indexed=0, TEST_opened=False,
        class_level_proxy=True, membership_global_indices=[i for i in range(len(manifest)) if legal[i]])


def saved_predictions(val_rows):
    import numpy as np
    result, members = {}, []
    for root, seal_name, name, arms in [(MAIN, 'FINAL_VAL_COMPLETE.json', 'VAL_predictions.npz', ('B','C','D')),
                                      (TOP3, 'VAL_COMPLETE.json', 'predictions_and_geometry.npz', ('M',))]:
        path = root/'evaluation'/name
        require(sha(path) == read(root/seal_name)['artifact_sha256'][name], 'saved predictions seal')
        with np.load(path, allow_pickle=False) as saved:
            require(list(map(str,saved['image_ids'])) == [r['image_id'] for r in val_rows], 'prediction image order')
            require(np.array_equal(saved['labels'], [int(r['class_id']) for r in val_rows]), 'prediction task labels')
            accessed = ['image_ids','labels']
            for s in range(4):
                for arm in arms:
                    key = f'seed{s}_{arm}'
                    result[key] = {n: saved[key+'_'+n] for n in ('p','logits')}
                    accessed.extend(key+'_'+n for n in ('p','logits'))
            members.append(dict(path=str(path.relative_to(ROOT)), accessed_members=accessed,
                                concept_truth_read=False))
    return result, members


def features(val_rows, train_rows):
    import numpy as np
    result = []
    for split, path, audit, wanted, key in [
        ('VAL', BASE/'evaluation/VAL_DINO_features.npz', BASE/'evaluation/VAL_DINO_cache_audit.json',val_rows,'features'),
        ('TRAIN_L',BASE/'TRAIN_DINO_views.npz',BASE/'TRAIN_DINO_cache_audit.json',train_rows,'primary')]:
        require(sha(path)==read(audit)['cache_sha256'], 'DINO feature cache seal '+split)
        with np.load(path, allow_pickle=False) as data:
            ids = list(map(str, data['image_ids']))
            index = {v:i for i,v in enumerate(ids)}
            order = [index[r['image_id']] for r in wanted]
            require(np.array_equal(data['labels'][order], [int(r['class_id']) for r in wanted]), 'DINO labels '+split)
            require(list(map(str,data['image_sha256'][order])) == [r['image_sha256'] for r in wanted], 'DINO image SHA '+split)
            value = data[key][order]
            require(value.shape==(len(wanted),768) and value.dtype==np.float32 and np.isfinite(value).all(), 'DINO cache shape')
            result.append(value)
    return np.concatenate(result)
