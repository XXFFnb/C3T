"""Frozen protocol and IO boundary for the separate P1 audit."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
DEFAULT = PACKAGE / 'runs/stagea0_ft0123'
P0 = ROOT / 'cub_heldout_polarity/runs/stagea0_ft0123'
MAIN = ROOT / 'c3t_finetune_seeds/runs/stagea0_ft123'
TOP3 = ROOT / 'multi_competitor_c3t/runs/stagea0_ft0123'
ORIGIN = ROOT / 'c3t/runs/seed0'
BASE = ROOT / 'dino_sscbe/runs/seed0'
METHODS = ('B', 'C', 'D', 'M')
NAMES = {'B': 'B', 'C': 'C', 'D': 'C3T Top-1', 'M': 'C3T Top-3'}
PAIRS = (('D', 'B'), ('M', 'B'), ('D', 'C'), ('M', 'C'))
BUDGETS = (1, 3, 5)
STRATA = ('all', 'model_initial_correct', 'model_initial_wrong',
          'B_initial_correct', 'B_initial_wrong')
LOGIT_ATOL, LOGIT_RTOL, PROB_ATOL = 0.0003, 1e-5, 3e-6
STAGEA_SHA = '84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c'


def require(value, message):
    if not value:
        raise RuntimeError('CUB_INTERVENTION_STOP: ' + message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def array_sha(value):
    a = value.copy(order='C')
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def rows(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def csv_write(path, data):
    data = list(data)
    require(data, 'cannot write an empty result CSV')
    fields = list(dict.fromkeys(k for r in data for k in r))
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(data)


def setup(out):
    out = out.resolve()
    require(out.is_relative_to(PACKAGE / 'runs'), 'outputs must stay inside cub_concept_intervention/runs')
    out.mkdir(parents=True, exist_ok=True)
    for key, name in [('TMPDIR', 'tmp'), ('MPLCONFIGDIR', 'matplotlib'), ('TORCHINDUCTOR_CACHE_DIR', 'inductor')]:
        p = out / 'runtime' / name
        p.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(p)
    import tempfile
    tempfile.tempdir = os.environ['TMPDIR']
    return out


def identities():
    complete = read(P0 / 'COMPLETE.json')
    info = complete['checkpoint_identities']
    require(set(info) == {f'seed{s}_{a}' for s in range(4) for a in METHODS}, '16 frozen endpoints')
    current = {k: v for k, v in read(MAIN / 'evaluation/checkpoint_identities.json').items() if v['arm'] in METHODS[:3]}
    current.update({k: v for k, v in read(TOP3 / 'evaluation/checkpoint_identities.json').items() if v['arm'] == 'M'})
    require(current == info, 'P0 and historical endpoint identities disagree')
    for s in range(4):
        for a in METHODS:
            d = info[f'seed{s}_{a}']
            require(d['stagea_seed'] == 0 and d['finetune_seed'] == s and d['arm'] == a
                    and d['epoch'] == 20 and d['optimizer_updates'] == 1500 and d['strict_loaded'], 'fixed endpoint metadata')
    return info


def input_paths(info, keys=None):
    keys = list(info) if keys is None else list(keys)
    paths = [P0 / x for x in ['COMPLETE.json', 'SUMMARY_COMPLETE.json', 'PROTOCOL.json',
             'INPUT_SHA256.json', 'ATTRIBUTE_AUDIT.json', 'REPLAY_AUDIT.json', 'pool_cache.json', 'pool512.npy']]
    paths += [MAIN / 'evaluation/checkpoint_identities.json', TOP3 / 'evaluation/checkpoint_identities.json',
              MAIN / 'FINAL_VAL_COMPLETE.json', TOP3 / 'VAL_COMPLETE.json',
              MAIN / 'evaluation/VAL_predictions.npz', TOP3 / 'evaluation/predictions_and_geometry.npz',
              TOP3 / 'evaluation/image_manifest.csv', ORIGIN / 'TRAIN_L_attributes.npz',
              ORIGIN / 'TRAIN_ONLY_PREFLIGHT.json', ORIGIN / 'TRAIN_L_attribute_members.csv',
              ORIGIN / 'TRAIN_manifest.csv', BASE / 'evaluation/VAL_DINO_features.npz',
              BASE / 'evaluation/VAL_DINO_cache_audit.json',
              ROOT / 'cub_val1196/runs/sensitivity_v1/RUN_COMPLETE.json',
              ROOT / 'cub_val1196/runs/sensitivity_v1/PROXY_PROVENANCE_FINDING.json',
              ROOT / 'CUB_HELDOUT_POLARITY_REPORT.md', ROOT / 'CUB_DATA_INTEGRITY_AUDIT.md',
              ROOT / 'CUB_VAL1196_SENSITIVITY.md']
    for key in keys:
        paths += [P0 / (key + '.npz'), ROOT / info[key]['path'],
                  (ROOT / info[key]['path']).parent / 'training_audit.json']
    paths += list(PACKAGE.glob('*.py'))
    paths += [ROOT / ('cub_heldout_polarity/' + x) for x in ['native.py', 'common.py']]
    return list(dict.fromkeys(p.resolve() for p in paths))


class ReadOnlyGuard:
    """Audit-hook barrier: no images/raw labels, undeclared evidence, network, or old writes."""
    def __init__(self, out, allowed, publish=False):
        self.out = out.resolve()
        self.allowed = {Path(p).resolve() for p in allowed}
        self.publish = publish
        self.reads = set()

    def hook(self, event, args):
        if event in {'subprocess.Popen', 'os.system', 'socket.connect', 'socket.getaddrinfo', 'urllib.Request'}:
            raise PermissionError('CUB_INTERVENTION_STOP: subprocess/network forbidden')
        if event in {'os.remove', 'os.rmdir', 'os.mkdir', 'os.rename', 'os.link', 'os.symlink', 'os.chmod', 'os.utime'}:
            targets = args[:2] if event in {'os.rename', 'os.link', 'os.symlink'} else args[:1]
            for target in targets:
                if isinstance(target, (str, bytes, os.PathLike)) and not Path(os.fsdecode(target)).resolve().is_relative_to(self.out):
                    raise PermissionError('CUB_INTERVENTION_STOP: old-data mutation forbidden')
        if event != 'open' or not args or isinstance(args[0], int):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        mode, flags = args[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags, int) and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)))
        if writing:
            if p.is_relative_to(self.out) or (self.publish and p == ROOT / 'CUB_CONCEPT_INTERVENTION_REPORT.md'):
                return
            raise PermissionError('CUB_INTERVENTION_STOP: write outside P1 outputs: ' + str(p))
        if p in self.allowed:
            self.reads.add(str(p.relative_to(ROOT)))
            return
        if p.is_relative_to(self.out):
            return
        if p.is_relative_to(ROOT) and (p.suffix in {'.py', '.pyc', '.pyi', '.so'} or p.is_relative_to(ROOT / '.venv')):
            return
        if p.is_relative_to(ROOT):
            raise PermissionError('CUB_INTERVENTION_STOP: undeclared evidence read: ' + str(p))


def protocol():
    return dict(protocol='CUB-P1-proxy-oracle-v1', device='cpu', StageA0_sha256=STAGEA_SHA,
        seeds=list(range(4)), methods=list(METHODS), checkpoint_epoch=20, updates=1500,
        interventions=list(BUDGETS), concept_index_base=0, class_index_base=0,
        partitions={'VAL1198': [], 'VAL1197': ['3310'], 'VAL1196': ['3310', '10474']},
        rivals='same-seed B historical saved logits; highest nontrue score; class-ID tie',
        candidates='sealed P0 fixed-B Top1 reliable TRAIN-L600 opposite-state mask',
        ranking='descending abs(sealed P0 B q), exact tie by ascending zero-based concept ID',
        intervention='p_k := TRAIN-L600 class proxy a_y,k; contexts, other probabilities and head fixed',
        no_candidates='no-op, keep image in denominator', fewer_candidates='use all available; report actual count',
        native_precision='FP32 native CEM mixture and linear head; no logit shift added to historical GPU logits',
        forward='reuse sealed frozen pool/DINO caches; one concept-generator call per image/model; no generator call per intervention',
        batch_size=16, logit_atol=LOGIT_ATOL, logit_rtol=LOGIT_RTOL, probability_atol=PROB_ATOL,
        numeric_audit='original historical GPU tolerances remain unchanged; failure disclosed, never silently relabelled as exact replay',
        primary_baseline='same CPU forward as post-intervention; historical GPU baseline reported separately',
        strata=list(STRATA), subgroup_comparability='model strata are method dependent; B strata are shared within seed',
        macro_f1='200 fixed task classes, zero division = 0',
        balanced_accuracy='mean recall over true-label-supported classes; report support; all VAL partitions contain all 200',
        averaging='unweighted 4-seed mean and sample SD, ddof=1; same-image seeds not independent datasets',
        proxy_oracle_not_image_level_causality=True, upstream_proxy_provenance='UNRESOLVED; inherit P0-2 finding',
        TEST_opened=False, VAL_concept_labels_read=False, TRAIN_U_concepts_read=False,
        training=False, checkpoint_selection=False, threshold_selection=False)
