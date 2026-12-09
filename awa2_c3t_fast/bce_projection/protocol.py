"""Frozen experiment contract; importing this file never initializes torch."""
from pathlib import Path

from ..common import PACKAGE, ROOT, require, sha
from ..resampling.protocol import EPOCHS, EXPOSURES, STAGEA, UPDATES, NAME

ARMS = ('P', 'N')
MODULES = ('context', 'adapter')
SOURCE_RUN = PACKAGE/'runs/awa2_concept_resampling_ft0'
DEFAULT_RUN = PACKAGE/'runs/awa2_bce_projection_ft0_v2'
VAL_CACHE_RUN = PACKAGE/'runs/awa2_c3t_e3_ft0'
STOP_RATIO = .10
STOP_FRACTION = .50


def experiment_source():
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))}


def objective_spec(arm):
    require(arm in ARMS, 'only frozen FT0 P/N experiments are supported')
    return dict(base='CE+0.05*KL+0.10*BCE_L', extra_BCE_weight=.10,
        C3T_weight=.025, C3T_k=3, C3T_normalization='mean over valid TRAIN-L triples',
        intervention='modulewise_BCE_projection' if arm == 'P' else 'modulewise_norm_control',
        modules=list(MODULES), coefficient_detached=True, second_order=False,
        stop_ratio=STOP_RATIO, stop_fraction=STOP_FRACTION)


def group_name(name):
    if 'concept_context_generators.' in name:
        return 'context'
    if 'adapter.' in name:
        return 'adapter'
    if 'concept_prob_generators.' in name:
        return 'probability'
    if 'c2y_model.' in name:
        return 'head'
    return 'frozen'


def source_files(source):
    """Exact read-only TRAIN artifacts; evaluation files are deliberately absent."""
    names = ['INPUTS_READY.json', 'TRAIN_file_stats.json', 'environment.json',
        'RESAMPLING_READY.json', 'ENTRY_CPU_CHECK.json', 'sampling/schedule_FT0.npy',
        'cache/COMPLETE.json', 'cache/pool.npy', 'cache/dino.npy', 'cache/view_receipts.json']
    for arm in ('S-C', 'S-E3'):
        names.extend(f'finetune_seed0/{arm}/{n}' for n in ('IDENTITY.json',
            'TRAINING_COMPLETE.json', 'RESAMPLING_COMPLETE.json', 'supervision_trace.csv',
            'diagnostics.csv', 'epoch_curves.json', 'final_epoch20.pt', 'final_epoch20.json'))
    return [Path(source)/name for name in names]
