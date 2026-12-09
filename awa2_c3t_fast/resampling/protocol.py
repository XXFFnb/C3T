"""Frozen, label-permission-preserving resampling; no numerical imports at entry."""
from pathlib import Path

from ..common import PACKAGE, ROOT, require, sha

NAME = 'TRAIN_L_EMPTY_BATCH_CLASS_MATCHED_REPLACEMENT_V1'
EPOCHS = 20
BATCH_SIZE = 64
IMAGES = 29773
UPDATES = 9320
EXPOSURES = EPOCHS * IMAGES
ARMS = ('S-C', 'S-E3')
WEIGHTS = {'S-C': 0.0, 'S-E3': 0.025}
DEFAULT_RUN = PACKAGE/'runs/awa2_concept_resampling_ft0'
AUDIT_DIR = PACKAGE/'runs/awa2_concept_resampling_feasibility'
STAGEA = PACKAGE/'runs/stagea_crop_first_v10'
BASELINE = PACKAGE/'runs/full_experiment_v14'
E3_RUN = PACKAGE/'runs/awa2_c3t_e3_ft0'


def objective_spec(arm):
    require(arm in ARMS, 'unregistered resampling arm')
    return dict(base='CE+0.05*KL+0.10*BCE_L', extra_BCE_weight=0.10,
                C3T_k=3, C3T_weight=WEIGHTS[arm],
                C3T_normalization='mean over valid TRAIN-L triples')


def original_schedule(count, epochs, seed):
    import numpy as np
    rng = np.random.RandomState(120031 + seed)
    return np.stack([rng.permutation(count) for _ in range(epochs)]).astype(np.int64)


def resampled_schedule(labels, legal, seed, *, epochs=EPOCHS, batch_size=BATCH_SIZE):
    """Fill only L-empty batches, replacing one U by a same-class authorized L.

    The original within-batch class histogram and all original L occurrences are
    preserved. Each class cycles through shuffled L donors, so additional donor
    counts within a class differ by at most one. RNGs are private and TRAIN-only.
    The original partial final batch is retained; there is no padding or drop.
    """
    import numpy as np
    labels, legal = np.asarray(labels), np.asarray(legal)
    require(labels.ndim == 1 and legal.shape == labels.shape and legal.dtype == bool,
            'invalid TRAIN resampling metadata')
    require(seed in range(4), 'only predefined FT0-FT3 schedule seeds are permitted')
    donors = {int(c): np.flatnonzero(legal & (labels == c)) for c in np.unique(labels)}
    require(all(len(values) for values in donors.values()), 'every class needs an authorized L donor')
    original = original_schedule(len(labels), epochs, seed)
    result = original.copy()
    slots_rng = np.random.RandomState(730031 + seed)
    donors_rng = np.random.RandomState(830031 + seed)
    queues, positions, replacements = {}, {}, []
    for epoch in range(epochs):
        for start in range(0, len(labels), batch_size):
            ids = original[epoch, start:start+batch_size]
            if legal[ids].any():
                continue
            offset = int(slots_rng.randint(len(ids)))
            removed = int(ids[offset])
            cls = int(labels[removed])
            if cls not in queues or positions[cls] == len(queues[cls]):
                queues[cls] = donors_rng.permutation(donors[cls])
                positions[cls] = 0
            added = int(queues[cls][positions[cls]])
            positions[cls] += 1
            result[epoch, start+offset] = added
            replacements.append(dict(seed=seed, epoch=epoch+1, batch=start//batch_size+1,
                slot=offset, removed_index=removed, added_index=added, class_id=cls))
    return original, result, replacements


def experiment_source():
    # All changing code is confined to this package; old training identities stay valid.
    paths = sorted(Path(__file__).parent.glob('*.py'))
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}
