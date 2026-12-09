"""Owner-run identities and preflight gates; no inference at import."""
import argparse
import os
from pathlib import Path
from .common import (PACKAGE, ORIGINAL, LIVE, PREPARED, ROOT, atomic_json, digest, protected_identity,
                     read_json, require, sha, source_identity)


DEFAULT = PACKAGE / 'runs/fp32_v1'


def arguments(description, stages):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--stage', choices=stages, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--run-dir', type=Path, default=DEFAULT)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--persistent-workers', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--pin-memory', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--prefetch-factor', type=int, default=2)
    p.add_argument('--diagnostic-every', type=int, default=100)
    p.add_argument('--checkpoint-every', type=int, default=500)
    p.add_argument('--resume', action='store_true', help='Strict resume from this run\'s latest full-state checkpoint')
    p.add_argument('--stagea-run',type=Path,help='Explicit completed fast StageA100 run; default is original final StageA100')
    return p


def settings(args):
    require(args.diagnostic_every > 0 and args.checkpoint_every > 0, 'intervals must be positive')
    require(args.num_workers >= 0 and args.prefetch_factor > 0, 'loader settings invalid')
    return {key: getattr(args, key) for key in ('num_workers','persistent_workers','pin_memory','prefetch_factor',
                                              'diagnostic_every','checkpoint_every')}


def load_inputs(guard):
    from awa2_c3t_generalization.stagea_runtime import train_inputs
    from awa2_c3t_generalization.prepare_v2 import approved_protocol
    rows, c = train_inputs(guard)
    return approved_protocol(), rows, c


def prepared_identity(out):
    path = out / 'INPUTS_READY.json'
    ready = read_json(path)
    require(ready['status'] == 'PASS_ONCE_TRAIN_IDENTITIES' and ready['protected'] == protected_identity(),
            'new one-time preparation receipt missing/changed')
    require(sha(out/'TRAIN_file_stats.json') == ready['TRAIN_stats_sha256'], 'TRAIN stat manifest changed')
    for item in read_json(out/'TRAIN_file_stats.json'):
        stat = Path(item['path']).stat()
        require([stat.st_size, stat.st_mtime_ns] == item['stat'], 'TRAIN file metadata changed; new input audit required')
    # This is metadata validation, not a repeated image read/hash/decode.
    return sha(path)


def ft_initialization(args,out):
    from .lineage import completed_stagea
    selected = completed_stagea(args.stagea_run)
    prepared_identity(out)
    ready = read_json(out/'INPUTS_READY.json')
    require(ready.get('scope')=='COMPLETED_STAGEA_FT_PIPELINE'
            and ready['selected_StageA']['sha256']==selected['sha256']
            and ready['selected_StageA']['run']==selected['run'], 'FT input audit binds a different StageA100')
    return selected


def cpu_gate():
    r = read_json(PACKAGE/'checks/CPU_REPORT.json')
    require(r['status'] == 'PASS_CPU_SYNTHETIC_SPEED_AND_RESUME' and r['source'] == source_identity(),
            'current CPU consistency/resume PASS required')


def identity(args, out, stage, **extra):
    return dict(implementation='awa2_c3t_fast_fp32_v2', stage=stage, source=source_identity(),
                protected=protected_identity(), input_sha256=prepared_identity(out),
                environment=read_json(out/'environment.json'), settings=settings(args), **extra)


def bind(directory, value):
    path = directory/'IDENTITY.json'
    if path.exists():
        require(read_json(path) == value, 'immutable run identity changed')
    else:
        atomic_json(path, value)


def native_gate(path, expected):
    r = read_json(path)
    require(r['identity'] == expected and r['optimizer_updates'] == 0 and r['status'].startswith('PASS_'),
            'matching owner GPU native zero-update PASS required')


def failure(out, error):
    import time
    import traceback
    atomic_json(out/('FAILURE_'+str(time.time_ns())+'.json'),
                dict(error=repr(error), traceback=traceback.format_exc(), STOP=True,
                     VAL_opened=False, TEST_opened=False))
    if not isinstance(error, KeyboardInterrupt):
        atomic_json(out/'BLOCKED.json',dict(error=repr(error),core_or_runtime_failure_requires_review=True,
                                          automatic_resume_permitted=False))
