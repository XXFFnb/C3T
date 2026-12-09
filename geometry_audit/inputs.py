"""Pinned input identities and VAL-only access. Import numerical libraries inside the guard."""
import hashlib
import os
from collections import Counter

from cub_heldout_polarity.common import (ROOT, MAIN, TOP3, BASE, ORIGIN, DEFAULT, STAGEA_SHA,
                                        read, require, rows, sha)

ARMS = ('B', 'D', 'M')
KS = (3, 5, 10)
SEEDS = tuple(range(4))
OUT = ROOT/'geometry_audit/runs/stagea0_ft0123_v2'
SCHEMA = 'multi-rival-polarity-geometry-v2'
VAL_MANIFEST = TOP3/'evaluation/image_manifest.csv'
TRAIN_MANIFEST = ORIGIN/'TRAIN_manifest.csv'
TRAIN_PREFLIGHT = ORIGIN/'TRAIN_ONLY_PREFLIGHT.json'
DINO = BASE/'evaluation/VAL_DINO_features.npz'
PROXY = ORIGIN/'TRAIN_L_attributes.npz'
POOL = DEFAULT/'pool512.npy'
PROTOCOL = ROOT/'dino_sscbe/protocol.json'
MANIFESTS = [root/'evaluation/checkpoint_identities.json' for root in (MAIN, TOP3)]
SEALS = [MAIN/'FINAL_VAL_COMPLETE.json', TOP3/'VAL_COMPLETE.json']
PREDICTIONS = {MAIN/'evaluation/VAL_predictions.npz': ('B', 'D'),
               TOP3/'evaluation/predictions_and_geometry.npz': ('M',)}
ANCHORS = {
    DEFAULT/'INPUT_SHA256.json': '484ab1843723884b41fb2a55d95bce0d98ccb133ac0966a675b71a49522bdb76',
    DEFAULT/'pool_cache.json': 'a5904f826e2342eb1c4cb561c0960eace5837191a1da57ace2517137d693f9e1',
    DEFAULT/'ATTRIBUTE_AUDIT.json': '11e670eb378422703ebce62ed02630e60aceec2025d45dcab68c7bff15db665e',
}
FROZEN_FILES = (PROTOCOL, *MANIFESTS, *SEALS, TRAIN_PREFLIGHT, TRAIN_MANIFEST, VAL_MANIFEST,
                DINO, PROXY, *PREDICTIONS)


def pool_prefix(path, receipt, val, labeled, *, load_features):
    """Certify every row before hashing payload bytes or exposing a numeric row."""
    import numpy as np
    identity = receipt['identity']
    order = val + labeled
    nval = len(val)
    require(receipt['images'] == len(order), 'unaccounted pool rows')
    for key, field in [('image_ids', 'image_id'), ('image_sha256', 'image_sha256')]:
        require(identity[key] == [r[field] for r in order], 'pool row provenance '+key)
    require(len(set(identity['image_ids'])) == len(order), 'duplicate pool ID')
    with path.open('rb', buffering=0) as stream:
        require(np.lib.format.read_magic(stream) == (1, 0), 'historical pool NPY version')
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        offset = stream.tell()
        size = os.fstat(stream.fileno()).st_size
        require(shape == (len(order), 512) and not fortran and dtype.str == '<f4', 'pool layout')
        stride = shape[1]*dtype.itemsize
        require(size == offset + len(order)*stride, 'trailing or missing pool payload')
        stream.seek(0)
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        require(digest == receipt['sha256'], 'pool file SHA256')
        pool = None
        if load_features:
            # Mapping length excludes every byte of the TRAIN-L suffix. Return only a VAL copy.
            mapping = np.memmap(stream, dtype=dtype, mode='r', offset=offset, shape=(nval, 512))
            pool = np.array(mapping, copy=True)
            del mapping
            require(np.isfinite(pool).all(), 'nonfinite VAL pool')
    audit = dict(file=path.name, shape=list(shape), npy_header_bytes=offset,
                 row_provenance=dict(VAL=nval, TRAIN_L=len(labeled), TEST=0),
                 integrity=dict(operation='SHA256 of opaque whole file', bytes=size, sha256=digest),
                 features=dict(operation='read-only prefix mmap' if load_features else 'metadata only',
                               rows_half_open=[0, nval] if load_features else [],
                               bytes_half_open=[offset, offset+nval*stride] if load_features else [],
                               VAL_rows=nval if load_features else 0, TRAIN_L_rows=0, TEST_rows=0))
    return pool, audit


def verify_inputs(access, *, load_features):
    """Both the metadata preflight and the formal runner use this exact gate."""
    hashes = {}
    def verify(path, expected):
        require(path.is_file(), 'missing input '+str(path))
        digest = sha(path)
        require(digest == expected, 'SHA256 mismatch '+str(path))
        hashes[str(path.relative_to(ROOT))] = digest

    for path, digest in ANCHORS.items():
        verify(path, digest)
    frozen = read(DEFAULT/'INPUT_SHA256.json')
    for path in FROZEN_FILES:
        verify(path, frozen[str(path.relative_to(ROOT))])
    for seal, manifest, prediction in zip(SEALS, MANIFESTS, PREDICTIONS):
        artifacts = read(seal)['artifact_sha256']
        files = [manifest, prediction]
        if seal == SEALS[1]:
            files.append(VAL_MANIFEST)
        require(all(artifacts[p.name] == hashes[str(p.relative_to(ROOT))] for p in files),
                'historical VAL completion receipt '+str(seal))
    source = read(PROTOCOL)['seed_sources']['0']
    stagea = ROOT/source['checkpoint']
    require(source['checkpoint_sha256'] == STAGEA_SHA, 'StageA0 source')
    access.allowed.add(stagea.resolve())
    verify(stagea, STAGEA_SHA)
    main, multi = (read(path) for path in MANIFESTS)
    endpoints = {}
    for seed in SEEDS:
        signatures = []
        original_d = f'seed{seed}_D'
        require(all(main[original_d][f] == multi[original_d][f] for f in
                    ('path', 'finetune_seed', 'checkpoint_sha256', 'training_audit_sha256', 'full_state_sha256')),
                'Top-3 historical Top-1 reference '+original_d)
        for arm in ARMS:
            key = f'seed{seed}_{arm}'
            record = (multi if arm == 'M' else main)[key]
            require((record['finetune_seed'], record['stagea_seed'], record['arm'], record['epoch'],
                     record['optimizer_updates'], record['strict_loaded']) == (seed, 0, arm, 20, 1500, True),
                    'endpoint identity '+key)
            endpoint = ROOT/record['path']
            log_path = endpoint.parent/'training_audit.json'
            for path, field in [(endpoint, 'checkpoint_sha256'), (log_path, 'training_audit_sha256')]:
                expected = frozen[str(path.relative_to(ROOT))]
                require(expected == record[field], 'historical endpoint receipt '+key)
                access.allowed.add(path.resolve())
                verify(path, expected)
            log = read(log_path)
            require(log['status'] == 'COMPLETE' and log['arm'] == arm and log['epoch'] == 20 and
                    log['optimizer_updates'] == 1500 and log['initial_checkpoint_sha256'] == STAGEA_SHA and
                    log['checkpoint_sha256'] == record['checkpoint_sha256'] and not log['VAL_opened'] and
                    not log['TEST_opened'] and log['TRAIN_U_concept_GT_used'] == 0, 'training record '+key)
            signatures.append((log['initial_state_sha256'], log['adapter_initial_sha256'], log['schedule_sha256'],
                               log.get('cache_sha256') or log['cache_audit']['CLS_sha256'],
                               tuple(r['sample_and_seed_sha256'] for r in log['data_receipts'])))
            endpoints[key] = record
        require(signatures.count(signatures[0]) == len(ARMS), f'unmatched FT{seed} arms')

    val = rows(VAL_MANIFEST)
    labeled = [r for r in rows(TRAIN_MANIFEST) if r['concept_L'] == 'True']
    attr = read(DEFAULT/'ATTRIBUTE_AUDIT.json')
    pre = read(TRAIN_PREFLIGHT)
    require(len(val) == 1198 and [int(r['index']) for r in val] == list(range(1198))
            and all(0 <= int(r['class_id']) < 200 for r in val), 'VAL1198 identity')
    require(len(labeled) == pre['contributor_images'] == attr['legal_images'] == 600 and
            Counter(int(r['class_id']) for r in labeled) == {y:3 for y in range(200)} and
            [int(r['global_index']) for r in labeled] == attr['membership_global_indices'] and
            pre['attributes_sha256'] == hashes[str(PROXY.relative_to(ROOT))] and
            pre['legal_L_targets_sha256'] == attr['legal_L_targets_sha256'] and
            not pre['TEST_opened'] and not pre['VAL_opened'], 'TRAIN-L600 proxy provenance')
    receipt = read(DEFAULT/'pool_cache.json')
    pool, audit = pool_prefix(POOL, receipt, val, labeled, load_features=load_features)
    hashes[str(POOL.relative_to(ROOT))] = audit['integrity']['sha256']
    return val, endpoints, pool, dict(integrity_sha256=hashes, pool=audit,
                                     backbone=receipt['identity']['backbone_tensor_sha256'])


def val_arrays(val):
    """Record precisely which NPZ members were decoded, separately from file-level digests."""
    import numpy as np
    from cub_heldout_polarity.data import array_sha
    members = {}
    def arrays(path, names):
        with np.load(path, allow_pickle=False) as archive:
            selected = {name:archive[name] for name in names}
        members[str(path.relative_to(ROOT))] = list(selected)
        return selected

    ids = [r['image_id'] for r in val]
    labels = [int(r['class_id']) for r in val]
    cached = arrays(DINO, ('image_ids', 'labels', 'image_sha256', 'features'))
    dino_ids = list(map(str, cached['image_ids']))
    require(len(dino_ids) == len(val) and set(dino_ids) == set(ids), 'exclusive VAL DINO cache')
    index = {key:j for j, key in enumerate(dino_ids)}
    ix = [index[key] for key in ids]
    require(list(map(str, cached['image_sha256'][ix])) == [r['image_sha256'] for r in val] and
            np.array_equal(cached['labels'][ix], labels), 'VAL DINO rows')
    features = cached['features'][ix]
    require(features.shape == (len(val), 768) and features.dtype == np.float32 and
            np.isfinite(features).all(), 'VAL DINO features')
    proxy = arrays(PROXY, ('states', 'reliable'))
    states, reliable = proxy['states'].astype(np.int8), proxy['reliable']
    attr = read(DEFAULT/'ATTRIBUTE_AUDIT.json')
    require(states.shape == reliable.shape == (200, 112) and reliable.dtype == bool and
            np.isin(states[reliable], (0,1)).all() and array_sha(states) == attr['states_array_sha256'] and
            array_sha(reliable) == attr['reliable_array_sha256'], 'TRAIN-L proxy arrays')

    logits = {}
    for path, arms in PREDICTIONS.items():
        keys = [f'seed{s}_{a}' for s in SEEDS for a in arms]
        data = arrays(path, ['image_ids', 'labels', *(key+'_logits' for key in keys)])
        require(list(map(str, data['image_ids'])) == ids and np.array_equal(data['labels'], labels),
                'historical prediction order '+str(path))
        for key in keys:
            scores = data[key+'_logits']
            require(scores.shape == (len(val), 200) and np.isfinite(scores).all(), 'native logits '+key)
            logits[key] = scores
    return features, states, reliable, logits, members
