"""Standard-library protocol, provenance and strict read-only input boundary."""
import csv
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
DEFAULT = PACKAGE/'runs/stagea0_ft0123'
MAIN = ROOT/'c3t_finetune_seeds/runs/stagea0_ft123'
TOP3 = ROOT/'multi_competitor_c3t/runs/stagea0_ft0123'
ORIGIN = ROOT/'c3t/runs/seed0'
BASE = ROOT/'dino_sscbe/runs/seed0'
STAGEA_SHA = '84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c'
METHODS = ('B', 'C', 'D', 'M')
LABELS = dict(B='B', C='C', D='C3T Top-1', M='C3T Top-3')
PAIRS = (('D','B'), ('M','B'), ('D','C'), ('M','C'))


def require(value, message):
    if not value:
        raise RuntimeError('CUB_HELDOUT_STOP: '+message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    if path.exists():
        require(read(path) == value, 'existing output differs: '+str(path))
    else:
        path.write_text(text)


def rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def csv_write(path, data):
    data = list(data)
    require(data, 'empty CSV: '+str(path))
    keys = list(dict.fromkeys(k for row in data for k in row))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(data)


def setup(out):
    require(out.resolve().is_relative_to(PACKAGE/'runs'), 'isolated output only')
    out.mkdir(parents=True, exist_ok=True)
    for variable, suffix in [('TMPDIR','tmp'),('MPLCONFIGDIR','matplotlib'),('TORCHINDUCTOR_CACHE_DIR','inductor')]:
        p = out/'runtime'/suffix
        p.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(p)
    import tempfile
    tempfile.tempdir = os.environ['TMPDIR']


def identities():
    result = read(MAIN/'evaluation/checkpoint_identities.json')
    result = {k: v for k, v in result.items() if v['arm'] in ('B','C','D')}
    result.update({k: v for k, v in read(TOP3/'evaluation/checkpoint_identities.json').items() if v['arm']=='M'})
    require(set(result) == {f'seed{s}_{a}' for s in range(4) for a in METHODS}, '16 frozen endpoints required')
    for k, row in result.items():
        require(row['stagea_seed']==0 and row['epoch']==20 and row['optimizer_updates']==1500
                and row['strict_loaded'], 'wrong endpoint '+k)
    return result


def input_paths(info):
    paths = [MAIN/'FINAL_VAL_COMPLETE.json', MAIN/'evaluation/checkpoint_identities.json',
        MAIN/'evaluation/VAL_predictions.npz', MAIN/'evaluation/split_access_and_duplicate_sensitivity_audit.json',
        TOP3/'VAL_COMPLETE.json', TOP3/'evaluation/checkpoint_identities.json',
        TOP3/'evaluation/predictions_and_geometry.npz', TOP3/'evaluation/image_manifest.csv',
        BASE/'evaluation/VAL_DINO_features.npz', BASE/'TRAIN_DINO_views.npz',
        BASE/'TRAIN_DINO_cache_audit.json', BASE/'evaluation/VAL_DINO_cache_audit.json',
        ORIGIN/'TRAIN_manifest.csv', ORIGIN/'TRAIN_L_attributes.npz', ORIGIN/'TRAIN_ONLY_PREFLIGHT.json',
        ORIGIN/'TRAIN_L_attribute_members.csv', ORIGIN/'concept_order.json', ROOT/'dino_sscbe/protocol.json']
    c = read(ROOT/'dino_sscbe/protocol.json')
    paths.extend(ROOT/c[k] for k in ('train',))
    paths.append(ROOT/c['seed_sources']['0']['provenance'])
    for row in info.values():
        p = ROOT/row['path']
        paths.extend([p, p.parent/'training_audit.json'])
    return paths


def guard(out, inputs, image_rows, publish_report=False):
    from c3t_strong_teacher_kd.guard import Guard
    class EvalGuard(Guard):
        def audit(self, event, args):
            if event=='open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
                p = Path(os.fsdecode(args[0])).resolve()
                lower = p.name.lower()
                mode, flags = args[1:3]
                writing = (isinstance(mode,str) and any(c in mode for c in 'wax+')) or (
                    isinstance(flags,int) and bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)))
                if publish_report and writing and p==ROOT/'CUB_HELDOUT_POLARITY_REPORT.md':
                    return
                if (lower=='val.pkl' or (lower.startswith('test') and p.suffix.lower() not in {'.py','.pyc','.pyi','.so'})
                        or '/final_test/' in str(p)):
                    self.deny(event, args)
            return super().audit(event, args)
    g = EvalGuard(out, 'P0_CPU_EVALUATION', inputs, [], ROOT/'data/CUB_200_2011/images')
    g.images = {ROOT/'data/CUB_200_2011/images'/r['physical_key'] for r in image_rows}
    return g
